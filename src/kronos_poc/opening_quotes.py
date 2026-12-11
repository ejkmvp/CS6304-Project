from __future__ import annotations

import json
import logging
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import file_sha256, fingerprint, resolve_path, utc_us, write_json
from .content_study import (
    BASIS_POINTS,
    SWAP_SEEDS,
    _baseline_and_windows,
    _forecast,
    _macro,
    _market_bars,
    _paired_delta,
    _walk_forward_forecasts,
)
from .prepare import MINUTE_US, ForecastDataset, iter_bin_tweet_texts
from .storage import SQLiteStore, require_manifest
from .text_swap import matched_text_sources

LOG = logging.getLogger(__name__)
PREOPEN_MINUTES = 120
ANCHOR = re.compile(r"\b(?:pre[- ]?(?:market|mkt|open)|before the (?:open|bell))\b", re.IGNORECASE)
CASHTAG = re.compile(r"\$([a-z]{1,8})\b", re.IGNORECASE)
NUMBER = r"(\d{1,2}(?:\.\d+)?)\s*%"
MOVE = re.compile(
    r"(?:\b(up|higher|rose|risen|jump(?:s|ed)?|gain(?:s|ed)?|rall(?:y|ies|ied)|"
    r"down|lower|fell|fallen|drop(?:s|ped)?|sink(?:s)?|sank|slid(?:e[sd]?)?|declin(?:e[sd]?))"
    r"\s+(?:by\s+|about\s+|more than\s+)?|([+\-−])\s*)~?" + NUMBER + r"(?!\w)",
    re.IGNORECASE,
)
DOWN = {"down", "lower", "fell", "fallen", "drop", "drops", "dropped", "sink", "sinks", "sank",
        "slid", "slide", "slides", "slided", "decline", "declines", "declined", "-", "−"}
CLAUSE = re.compile(r"[;\n]|(?<=[.!?])\s+")


def reported_move_bp(text, ticker, aliases):
    def tags(body):
        return {aliases.get(tag, tag) for tag in (symbol.upper() for symbol in CASHTAG.findall(body))}

    if "%" not in text or tags(text) != {ticker}:
        return None
    quotes = set()
    for clause in CLAUSE.split(text):
        anchors = [match.start() for match in ANCHOR.finditer(clause)]
        if not anchors or tags(clause) != {ticker}:
            continue
        for match in MOVE.finditer(clause):
            if min(abs(match.start() - anchor) for anchor in anchors) > 60:
                continue
            if re.match(r"\s*(?:upside|downside)\b", clause[match.end():], re.IGNORECASE):
                continue
            direction, sign, magnitude = match.groups()
            value = float(magnitude)
            if value <= 25:
                quotes.add((-1 if (direction or sign).lower() in DOWN else 1) * 100 * value)
    return next(iter(quotes)) if len(quotes) == 1 else None


def _load_opening_quotes(data):
    directory = data.directory / "opening-quotes"
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise ValueError("Run prepare-opening-quotes for this dataset")
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    spec = saved["spec"]
    path = directory / "quotes.npz"
    if (spec["dataset_signature"] != data.manifest["signature"] or fingerprint(spec) != saved["signature"]
            or file_sha256(path) != spec["array_sha256"]):
        raise ValueError("The opening quotes must match the dataset and pass checksum verification")
    with np.load(path, allow_pickle=False) as arrays:
        features = (arrays["activity"], arrays["reported"], arrays["quote_bp"])
    if any(x.shape != data.arrays["bin_counts"].shape for x in features):
        raise ValueError("The opening quote feature shape must match the exported bins")
    return *features, saved["signature"]


def build_opening_quotes(cfg, store):
    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    data = ForecastDataset(directory, "train", verify=True)
    output = directory / "opening-quotes"
    if output.exists():
        _, reported, _, signature = _load_opening_quotes(data)
        return {"path": str(output), "signature": signature, "bins_with_quotes": int(np.count_nonzero(reported))}

    spec = data.manifest["spec"]
    dataset = spec["dataset_id"]
    imported = require_manifest(store, dataset, "tweets")
    if cfg["data"]["dataset_id"] != dataset or imported["signature"] != spec["tweet_import"]:
        raise ValueError("The stored tweets must match the dataset export")
    aliases = imported["provenance"]["data_settings"]["ticker_aliases"]
    if isinstance(store, SQLiteStore) and cfg["storage"].get("sqlite_warm_cache", False):
        store.warm_file_cache()
    arrays = data.arrays
    ends = arrays["bin_ends"]
    starts = np.where(arrays["bin_kinds"] == 1,
                      np.maximum(arrays["bin_starts"], ends - PREOPEN_MINUTES * MINUTE_US), ends)
    activity = np.zeros(len(ends), dtype=np.int32)
    reported = np.zeros_like(activity)
    quote_bp = np.zeros(len(ends), dtype=np.float64)
    width, remainder = divmod(len(ends), len(spec["tickers"]))
    if remainder:
        raise ValueError("Dataset bin layout does not match its ticker list")

    for index, ticker in enumerate(spec["tickers"]):
        offset = index * width
        bins = slice(offset, offset + width)
        quotes = {}
        LOG.info("Reading tweets before the opening bell for %s", ticker)
        for positions, texts in iter_bin_tweet_texts(cfg, store, ticker, starts[bins], ends[bins]):
            np.add.at(activity[bins], positions, 1)
            for position, text in zip(positions, texts):
                move = reported_move_bp(text, ticker, aliases)
                if move is not None:
                    slot = offset + position
                    reported[slot] += 1
                    quotes.setdefault(slot, set()).add(move)
        for slot, distinct_moves in quotes.items():
            quote_bp[slot] = np.median(list(distinct_moves))
    if (activity > arrays["bin_counts"]).any() or (reported > activity).any():
        raise ValueError("Opening tweet counts must be subsets of the exported bin counts")

    with tempfile.TemporaryDirectory(dir=directory, prefix=".opening-quotes-") as temporary:
        staging = Path(temporary)
        path = staging / "quotes.npz"
        np.savez(path, activity=activity, reported=reported, quote_bp=quote_bp)
        provenance = {"dataset_signature": data.manifest["signature"], "tweet_import": spec["tweet_import"],
                      "lookback_minutes": PREOPEN_MINUTES, "anchor": ANCHOR.pattern, "move": MOVE.pattern,
                      "aggregation": "median_of_distinct_signed_quotes", "array_sha256": file_sha256(path)}
        signature = fingerprint(provenance)
        write_json(staging / "manifest.json", {"spec": provenance, "signature": signature})
        staging.rename(output)
    return {"path": str(output), "signature": signature, "bins_with_quotes": int(np.count_nonzero(reported))}


def _opening_panel(data, bars):
    arrays = data.arrays
    spec = data.manifest["spec"]
    lookback = spec["preprocessing"]["lookback_bars"]
    width = len(arrays["bin_ends"]) // len(spec["tickers"])
    histories, targets, tickers = [], [], []
    for ticker in range(len(spec["tickers"])):
        offset = ticker * width
        kinds = arrays["bin_kinds"][offset:offset + width]
        regular = np.flatnonzero(kinds == 0) + offset
        overnight = np.flatnonzero(kinds == 1) + offset
        position = np.searchsorted(regular, overnight)
        covered = (position >= lookback) & (position < len(regular))
        position, overnight = position[covered], overnight[covered]
        window = regular[position[:, None] + np.arange(-lookback, 0)]
        target = regular[position]
        good = (np.isfinite(bars[window]).all(axis=(1, 2)) & np.isfinite(bars[target]).all(axis=1)
                & (arrays["bin_ends"][window[:, -1]] == arrays["bin_starts"][overnight])
                & (arrays["bin_ends"][overnight] == arrays["bin_starts"][target]))
        histories.append(np.column_stack((window[good], overnight[good])))
        targets.extend(target[good])
        tickers.extend(np.full(good.sum(), ticker))
    slots = np.concatenate(histories)
    start, end = arrays["bin_starts"][targets], arrays["bin_ends"][targets]
    split = np.full(len(slots), -1, dtype=np.int8)
    for code, name in enumerate(("train", "validation", "test")):
        bounds = spec["splits"][name]
        tz = spec["market"]["timezone"]
        split[(start >= utc_us(bounds["start"], tz)) & (end <= utc_us(bounds["end"], tz))] = code
    return {**arrays, "social_index": slots, "target": bars[targets], "ticker": np.asarray(tickers),
            "cutoff_us": start, "target_end_us": end, "last_close": bars[slots[:, lookback - 1], 3], "split": split}


def _quote_weight(actual, base, quotes, present, *, minimum=0.0):
    difference = quotes - base
    valid = present & (difference != 0)
    if not valid.any():
        raise ValueError("No training openings contain usable quoted moves")
    weights = abs(difference[valid])
    factors = (actual[valid] - base[valid]) / difference[valid]
    order = np.argsort(factors)
    middle = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return float(np.clip(factors[order[middle]], minimum, 1))


def study_opening_quotes(cfg, store, split):
    from threadpoolctl import threadpool_limits

    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    data = ForecastDataset(directory, split, verify=True)
    activity, reported, quotes, feature_signature = _load_opening_quotes(data)
    bars = _market_bars(data, store)
    arrays = _opening_panel(data, bars)
    training = np.flatnonzero(arrays["split"] == 0)
    score = np.flatnonzero(arrays["split"] == {"validation": 1, "test": 2}[split])
    indices = np.concatenate((training, score))
    panel = SimpleNamespace(arrays=arrays, manifest=data.manifest, indices=score)
    x, slots, _, _, stamps = _baseline_and_windows(panel, bars, indices)
    overnight = slots[:, -1]
    x = np.column_stack((x, np.log1p(activity[overnight])))
    count_x = np.column_stack((x, np.log1p(reported[overnight])))
    y = BASIS_POINTS * (arrays["target"][indices, 3] / arrays["last_close"][indices] - 1)
    n_train = len(training)
    fit, evaluate = slice(None, n_train), slice(n_train, None)
    train_days = stamps[fit].tz_localize(None).to_numpy().astype("datetime64[D]")
    with threadpool_limits(limits=4):
        base, = _forecast("return", x[fit], y[fit], [x[evaluate]])
        count_base, = _forecast("return", count_x[fit], y[fit], [count_x[evaluate]])
        fitted, oof = _walk_forward_forecasts("return", count_x[fit], y[fit], train_days)
    calibration = overnight[fit][fitted]
    weight = _quote_weight(y[fit][fitted], oof, quotes[calibration], reported[calibration] > 0)
    score_bins = overnight[evaluate]
    present = reported[score_bins] > 0
    aligned = count_base + weight * np.where(present, quotes[score_bins] - count_base, 0)
    sign_flip = count_base + weight * np.where(present, -quotes[score_bins] - count_base, 0)

    match_panel = SimpleNamespace(arrays={**arrays, "bin_counts": activity}, manifest=data.manifest, indices=score)
    swaps = [matched_text_sources(match_panel, seed, eligible_bins=reported > 0)[score_bins] for seed in SWAP_SEEDS]
    borrowed = [count_base + weight * np.where(present, quotes[donors] - count_base, 0) for donors in swaps]
    actual = y[evaluate]
    stock = np.array(data.manifest["spec"]["tickers"])[arrays["ticker"][score]]
    weeks = stamps[evaluate].tz_localize(None).to_period("W-FRI")
    errors = {"activity": abs(base - actual), "quote_count": abs(count_base - actual), "text": abs(aligned - actual),
              "borrowed": abs(np.stack(borrowed) - actual).mean(axis=0), "sign_flip": abs(sign_flip - actual),
              "zero": abs(actual)}
    outputs = {
        "ticker": stock, "cutoff_us": arrays["cutoff_us"][score], "target_end_us": arrays["target_end_us"][score],
        "actual_return_bp": actual,
        "actual_gap_bp": BASIS_POINTS * (arrays["target"][score, 0] / arrays["last_close"][score] - 1),
        "preopen_tweets": activity[score_bins], "quote_count": reported[score_bins], "quote_bp": quotes[score_bins],
        "activity_return_bp": base, "quote_count_return_bp": count_base, "text_return_bp": aligned,
        "sign_flip_return_bp": sign_flip,
        **{f"swap{seed}_return_bp": pred for seed, pred in zip(SWAP_SEEDS, borrowed)},
    }
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = resolve_path(cfg, cfg["training"]["output_dir"]) / "content-study"
    output = output / f"{tag}-opening-quotes-{split}-{uuid.uuid4().hex[:6]}"
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(outputs).to_csv(output / "predictions.csv", index=False)
    report = {
        "variant": "opening-quotes", "split": split, "train_samples": n_train, "score_samples": len(score),
        "dataset_signature": data.manifest["signature"], "feature_signature": feature_signature,
        "quote_weight": weight, "windows_with_quotes": int(present.sum()),
        "training_windows_with_quotes": int(np.count_nonzero(reported[overnight[fit]])),
        "swap_seeds": list(SWAP_SEEDS), "matched_quotes": [int(np.count_nonzero(bins != score_bins)) for bins in swaps],
        "mae_bp": {name: _macro(error, stock) for name, error in errors.items()},
        "mae_where_quoted_bp": {name: _macro(error[present], stock[present]) if present.any() else None
                               for name, error in errors.items()},
        "text_minus": {name: _paired_delta(errors["text"], errors[name], stock, weeks)
                       for name in ("activity", "quote_count", "borrowed", "sign_flip", "zero")},
        "output": str(output),
    }
    write_json(output / "metrics.json", report)
    return report
