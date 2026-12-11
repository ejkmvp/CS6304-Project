from __future__ import annotations

import logging
import re

import numpy as np

from .config import resolve_path
from .opening_quotes import CASHTAG
from .prepare import ForecastDataset, iter_bin_tweet_texts, load_bin_features, save_bin_features
from .storage import SQLiteStore, require_manifest

LOG = logging.getLogger(__name__)
BULLISH = re.compile(
    r"\b(?:bullish|(?:go|going) long|long position|buy(?:ing)? (?:here|the dip|calls|shares)|"
    r"bought (?:calls|shares)|adding (?:shares|to my long))\b", re.IGNORECASE,
)
BEARISH = re.compile(
    r"\b(?:bearish|(?:go|going) short|short position|shorting|sell(?:ing)? (?:here|the rip)|"
    r"buy(?:ing)? puts|bought puts|adding to my short)\b", re.IGNORECASE,
)
NEGATED = re.compile(r"\b(?:not|never|no longer)\s+(?:very\s+)?"
                     r"(?:bullish|bearish|(?:going\s+)?long|(?:going\s+)?short|buying|selling)\b", re.IGNORECASE)
FEATURES = ("bullish_minus_bearish", "stance_disagreement", "distinct_stance_count")


def trading_stance(text, ticker, aliases):
    bullish, bearish = bool(BULLISH.search(text)), bool(BEARISH.search(text))
    if bullish == bearish or NEGATED.search(text):
        return 0
    tags = {aliases.get(tag, tag) for tag in (symbol.upper() for symbol in CASHTAG.findall(text))}
    return int(bullish) - int(bearish) if tags == {ticker} else 0


def build_stance(cfg, store):
    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    data = ForecastDataset(directory, "train", verify=True)
    arrays = data.arrays
    counts = arrays["bin_counts"]
    signature = data.manifest["signature"]
    output = directory / "stance"
    if output.exists():
        _, feature_signature = load_bin_features(directory, "stance", signature, len(counts))
        return {"path": str(output), "signature": feature_signature, "features": list(FEATURES)}

    spec = data.manifest["spec"]
    dataset = spec["dataset_id"]
    imported = require_manifest(store, dataset, "tweets")
    if cfg["data"]["dataset_id"] != dataset or imported["signature"] != spec["tweet_import"]:
        raise ValueError("The stored tweets must match the dataset export")
    aliases = imported["provenance"]["data_settings"]["ticker_aliases"]
    if isinstance(store, SQLiteStore) and cfg["storage"].get("sqlite_warm_cache", False):
        store.warm_file_cache()
    width, remainder = divmod(len(counts), len(spec["tickers"]))
    if remainder:
        raise ValueError("Dataset bin layout does not match its ticker list")
    support = np.zeros(len(counts), dtype=np.int64)
    signs = np.zeros_like(support)
    for index, ticker in enumerate(spec["tickers"]):
        offset = index * width
        bins = slice(offset, offset + width)
        observed = np.zeros(width, dtype=np.int64)
        last_position = -1
        seen = set()
        LOG.info("Extracting explicit trading stances for %s", ticker)
        for positions, texts in iter_bin_tweet_texts(cfg, store, ticker, arrays["bin_starts"][bins],
                                                      arrays["bin_ends"][bins]):
            np.add.at(observed, positions, 1)
            for position, text in zip(positions, texts):
                if position != last_position:
                    seen.clear()
                    last_position = position
                vote = trading_stance(text, ticker, aliases)
                if vote and text not in seen:
                    seen.add(text)
                    support[offset + position] += 1
                    signs[offset + position] += vote
        if not np.array_equal(observed, counts[bins]):
            raise ValueError(f"Stance tweet counts do not match the exported bins for {ticker}")
    balance = signs / np.maximum(support, 1)
    disagreement = np.where(support > 0, 1 - np.abs(balance), 0)
    pooled = np.column_stack((balance, disagreement, np.log1p(support)))
    return save_bin_features(data, "stance", pooled, {
        "features": list(FEATURES), "bullish": BULLISH.pattern, "bearish": BEARISH.pattern,
        "negated": NEGATED.pattern, "tweet_import": spec["tweet_import"],
        "support": "log1p of distinct cleaned statements recognized per bin",
    })
