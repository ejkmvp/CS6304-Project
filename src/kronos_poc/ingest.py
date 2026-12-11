from __future__ import annotations

import csv
import hashlib
import html
import logging
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from .config import data_bounds, file_sha256, fingerprint, from_us, resolve_path, utc_us
from .storage import claim_import, encode_json, key, time_key

LOG = logging.getLogger(__name__)
CLEANING_VERSION = "nfkc-html-url-handle-space-v1"
FEATURES = ("open", "high", "low", "close", "volume", "amount")


def tweet_settings(cfg):
    # Market CSV/output/staging locations do not change the social dataset's semantics.
    fields = ("dataset_id", "tickers", "ticker_aliases", "start", "end", "drop_retweets",
              "language_filter", "min_text_chars", "publication_lag_seconds")
    return {name: cfg["data"][name] for name in fields}


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<!\w)@[A-Za-z0-9_]+", "@user", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_id(value: str) -> str:
    value = str(value).strip()
    if not value.isdigit():
        raise ValueError(f"Tweet ID must be an integer string (never a float): {value!r}")
    return value


def parse_publication(value: str) -> int:
    # Kaggle's post_date is Unix seconds, while normalized CSVs may use ISO timestamps.
    value = value.strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        from decimal import Decimal
        return int(Decimal(value) * 1_000_000)
    return utc_us(value)


def _csv_rows(path: Path, required):
    # Python's default field limit is too small for some long text fields.
    csv.field_size_limit(16 * 1024 * 1024)
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}; found {reader.fieldnames}")
        yield from reader


def _language_allowed(cfg, text):
    mode = cfg["data"]["language_filter"]
    if mode == "none":
        return True
    if mode != "langdetect":
        raise ValueError("language_filter must be none or langdetect")
    try:
        from langdetect import DetectorFactory, LangDetectException, detect
    except ImportError as exc:
        raise RuntimeError('Install the optional language dependency: pip install -e ".[language]"') from exc
    DetectorFactory.seed = 0
    try:
        return detect(text) == "en"
    except LangDetectException:
        return False


def ingest_tweets(cfg, store):
    tweet_path = resolve_path(cfg, cfg["data"]["tweet_csv"])
    mapping_path = resolve_path(cfg, cfg["data"]["company_tweet_csv"])
    LOG.info("Hashing tweet and company mapping CSVs")
    provenance = {
        "tweet_csv_sha256": file_sha256(tweet_path),
        "company_tweet_csv_sha256": file_sha256(mapping_path),
        "data_settings": tweet_settings(cfg), "cleaning_version": CLEANING_VERSION,
        "timezone": cfg["market"]["timezone"],
    }
    signature = fingerprint(provenance)
    dataset = cfg["data"]["dataset_id"]
    old = claim_import(store, dataset, "tweets", signature)
    if old and old.get("complete"):
        LOG.info("Identical completed tweet import exists; nothing to do")
        return old
    start, end = data_bounds(cfg)
    staging = resolve_path(cfg, cfg["data"]["staging_db"])
    staging.parent.mkdir(parents=True, exist_ok=True)
    counts, by_ticker = Counter(), Counter()
    aliases = cfg["data"]["ticker_aliases"]
    selected = set(cfg["data"]["tickers"])
    LOG.info("Building the local company/tweet index before sending tweet batches to HBase")
    with sqlite3.connect(staging) as db:
        db.execute("CREATE TABLE IF NOT EXISTS links (tweet_id TEXT, ticker TEXT, "
                   "PRIMARY KEY(tweet_id,ticker)) WITHOUT ROWID")
        db.execute("CREATE TABLE IF NOT EXISTS seen (tweet_id TEXT PRIMARY KEY, signature TEXT) WITHOUT ROWID")
        db.execute("DELETE FROM links")
        db.execute("DELETE FROM seen")
        pending = []
        mapping_rows = 0
        for row in _csv_rows(mapping_path, ["tweet_id", "ticker_symbol"]):
            mapping_rows += 1
            if mapping_rows % 1000000 == 0:
                LOG.info("Read %d company/tweet associations", mapping_rows)
            ticker = row["ticker_symbol"].strip().upper()
            ticker = aliases.get(ticker, ticker)
            if ticker in selected:
                pending.append((exact_id(row["tweet_id"]), ticker))
                if len(pending) >= 10000:
                    db.executemany("INSERT OR IGNORE INTO links VALUES (?,?)", pending)
                    db.commit()
                    pending.clear()
        db.executemany("INSERT OR IGNORE INTO links VALUES (?,?)", pending)
        db.commit()
        LOG.info("Local index ready; retaining tweet availability in [%s, %s)", from_us(start), from_us(end))
        for row in _csv_rows(tweet_path, ["tweet_id", "post_date", "body"]):
            counts["source_rows"] += 1
            if counts["source_rows"] % 100000 == 0:
                LOG.info("Read %s tweets; retained %s; outside dates %s; outside universe %s",
                         counts["source_rows"], counts["retained_tweets"], counts["outside_dates"],
                         counts["outside_universe"])
                db.commit()
            tweet_id = exact_id(row["tweet_id"])
            published = parse_publication(row["post_date"])
            available = published + int(cfg["data"]["publication_lag_seconds"] * 1_000_000)
            if not start <= available < end:
                counts["outside_dates"] += 1
                continue
            tickers = [r[0] for r in db.execute("SELECT ticker FROM links WHERE tweet_id=?", (tweet_id,))]
            if not tickers:
                counts["outside_universe"] += 1
                continue
            raw_text = row["body"] or ""
            if cfg["data"]["drop_retweets"] and re.match(r"^\s*RT\s+@", raw_text, re.IGNORECASE):
                counts["retweets_removed"] += 1
                continue
            cleaned = clean_text(raw_text)
            if len(cleaned) < cfg["data"]["min_text_chars"]:
                counts["short_text_removed"] += 1
                continue
            if not _language_allowed(cfg, cleaned):
                counts["language_removed"] += 1
                continue
            content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            identity = fingerprint([published, raw_text, tickers])
            inserted = db.execute("INSERT OR IGNORE INTO seen VALUES (?,?)", (tweet_id, identity))
            if not inserted.rowcount:
                prior = db.execute("SELECT signature FROM seen WHERE tweet_id=?", (tweet_id,)).fetchone()[0]
                if prior != identity:
                    raise ValueError(f"Conflicting duplicate tweet ID {tweet_id}; inspect source snapshots")
                counts["duplicate_ids"] += 1
                continue
            meta = {
                "tweet_id": tweet_id, "published_us": published, "available_us": available,
                "tickers": tickers, "content_hash": content_hash, "import_signature": signature,
                "source": "kaggle_top5", "cleaning_version": CLEANING_VERSION,
            }
            # Engagement is provenance only. No downstream feature path reads these fields.
            engagement = {name: row.get(name) for name in ("comment_num", "retweet_num", "like_num")}
            store.put("tweets", key(dataset, tweet_id), {
                b"text:raw": raw_text.encode("utf-8"), b"text:clean": cleaned.encode("utf-8"),
                b"meta:json": encode_json(meta), b"meta:engagement_ignored": encode_json(engagement),
            })
            for ticker in tickers:
                store.put("tweet_index", key(dataset, ticker, time_key(available), tweet_id), {
                    b"ref:tweet": key(dataset, tweet_id), b"ref:content_hash": content_hash.encode(),
                    b"meta:available_us": str(available).encode(),
                })
                by_ticker[ticker] += 1
            counts["retained_tweets"] += 1
        db.commit()
    result = {
        "signature": signature, "complete": True, "provenance": provenance,
        "bounds_us": [start, end], "counts": dict(counts), "by_ticker": dict(by_ticker),
        "coverage": "assumed archive coverage; file parsing completeness is not platform completeness",
    }
    if not counts["retained_tweets"]:
        raise ValueError("No eligible tweets; check source columns, selected stocks and date bounds")
    store.flush()
    store.put_json("manifests", key(dataset, "tweets"), result)
    store.flush()
    return result


def normalize_bar(row, cfg):
    market = cfg["market"]
    start = utc_us(row[market["timestamp_column"]], market["source_timezone"])
    interval = market["interval_minutes"] * 60 * 1_000_000
    if market["timestamp_label"] == "end":
        start -= interval
    elif market["timestamp_label"] != "start":
        raise ValueError("market.timestamp_label must be start or end")
    if start % interval:
        raise ValueError("Market timestamps must align to 15-minute boundaries; resample finer candles first")
    prices = [float(row[name]) for name in FEATURES[:4]]
    volume = float(row["volume"])
    if not all(math.isfinite(x) and x > 0 for x in prices) or not math.isfinite(volume) or volume < 0:
        raise ValueError(f"Invalid OHLCV at {row.get('symbol')} {row[market['timestamp_column']]}")
    opn, high, low, close = prices
    if low > min(opn, close) or high < max(opn, close) or low > high:
        raise ValueError("OHLC values violate candle bounds")
    policy = market["amount_policy"]
    if policy not in {"provided", "vwap", "ohlc", "vwap_or_ohlc"}:
        raise ValueError(f"Unknown amount policy {policy}")
    if row.get("amount", "") not in ("", None):
        amount, method = float(row["amount"]), "provided"
    elif policy in {"vwap", "vwap_or_ohlc"} and row.get("vwap", "") not in ("", None):
        amount, method = volume * float(row["vwap"]), "volume_times_vwap_proxy"
    elif policy in {"ohlc", "vwap_or_ohlc"}:
        amount, method = volume * float(np.mean(prices)), "volume_times_mean_ohlc_proxy"
    else:
        raise ValueError(f"amount_policy={policy} requires a corresponding amount/VWAP column")
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("Invalid amount")
    return {"start_us": start, "end_us": start + interval,
            "values": prices + [volume, amount], "amount_method": method}


def ingest_bars(cfg, store):
    path = resolve_path(cfg, cfg["data"]["market_csv"])
    provenance = {"csv_sha256": file_sha256(path), "market": cfg["market"],
                  "tickers": cfg["data"]["tickers"], "bounds_us": data_bounds(cfg)}
    signature = fingerprint(provenance)
    dataset = cfg["data"]["dataset_id"]
    old = claim_import(store, dataset, "bars", signature)
    if old and old.get("complete"):
        return old
    start, end = data_bounds(cfg)
    counts, by_ticker, seen = Counter(), Counter(), {}
    required = [cfg["market"]["timestamp_column"], "symbol", *FEATURES[:5]]
    for row in _csv_rows(path, required):
        counts["source_rows"] += 1
        ticker = row["symbol"].strip().upper()
        if ticker not in cfg["data"]["tickers"]:
            counts["outside_universe"] += 1
            continue
        bar = normalize_bar(row, cfg)
        if bar["start_us"] < start or bar["end_us"] > end:
            counts["outside_dates"] += 1
            continue
        row_key = key(dataset, ticker, time_key(bar["end_us"]))
        record_hash = fingerprint(bar)
        if row_key in seen:
            if seen[row_key] != record_hash:
                raise ValueError(f"Conflicting duplicate market bar: {row_key!r}")
            counts["duplicate_bars"] += 1
            continue
        seen[row_key] = record_hash
        meta = {**bar, "ticker": ticker, "source_signature": signature,
                "feed": cfg["market"]["feed"], "adjustment": cfg["market"]["adjustment"]}
        store.put("bars", row_key, {
            **{f"market:{name}".encode(): str(value).encode() for name, value in zip(FEATURES, bar["values"])},
            b"meta:json": encode_json(meta),
        })
        by_ticker[ticker] += 1
        counts["retained_bars"] += 1
    if not counts["retained_bars"]:
        raise ValueError("No market bars inside requested dates/universe")
    result = {"signature": signature, "complete": True, "provenance": provenance,
              "counts": dict(counts), "by_ticker": dict(by_ticker)}
    store.flush()
    store.put_json("manifests", key(dataset, "bars"), result)
    store.flush()
    return result


def audit_tweets(cfg, store):
    output = {}
    for ticker in cfg["data"]["tickers"]:
        monthly, dates = Counter(), []
        for _, columns in store.scan_prefix("tweet_index", key(cfg["data"]["dataset_id"], ticker, "")):
            stamp = from_us(int(columns[b"meta:available_us"])).tz_convert(cfg["market"]["timezone"])
            monthly[stamp.strftime("%Y-%m")] += 1
            dates.append(stamp.isoformat())
        output[ticker] = {"count": len(dates), "first": min(dates) if dates else None,
                          "last": max(dates) if dates else None, "by_month": dict(sorted(monthly.items()))}
    return output
