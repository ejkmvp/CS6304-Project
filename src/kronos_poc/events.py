from __future__ import annotations

import logging
import re

import numpy as np

from .config import resolve_path
from .prepare import ForecastDataset, iter_bin_tweet_texts, load_bin_features, save_bin_features
from .storage import SQLiteStore, require_manifest

LOG = logging.getLogger(__name__)
PATTERNS = {
    "earnings": r"\b(?:earnings|eps|quarterly results|earnings call)\b",
    "earnings_beat": r"\b(?:beat(?:s|ing)?|exceed(?:s|ed)?|top(?:s|ped)?)\s+(?:the\s+)?"
                     r"(?:\w+\s+){0,3}(?:estimates|expectations|consensus)\b",
    "earnings_miss": r"\b(?:miss(?:es|ed)?|falls? short of|below)\s+(?:the\s+)?"
                     r"(?:\w+\s+){0,3}(?:estimates|expectations|consensus)\b",
    "earnings_due": r"\b(?:earnings|report(?:s|ing)? results)\b.{0,36}"
                    r"\b(?:after (?:the )?(?:bell|close)|before (?:the )?(?:bell|open)|"
                    r"tonight|tomorrow|this week|after hours)\b",
    "guidance": r"\b(?:guidance|outlook|revenue forecast|profit forecast)\b",
    "guidance_raise": r"\b(?:rais(?:e[sd]?|ing)|lift(?:s|ed)?)\b.{0,38}\b(?:guidance|outlook)\b",
    "guidance_cut": r"\b(?:cut(?:s|ting)?|lowers?|lowered|slash(?:es|ed)?)\b.{0,38}\b(?:guidance|outlook)\b",
    "analyst_upgrade": r"\b(?:upgrad(?:e[sd]?|ing)|rais(?:e[sd]?|ing) (?:\w+ ){0,3}price targets?)\b",
    "analyst_downgrade": r"\b(?:downgrad(?:e[sd]?|ing)|(?:cut(?:s|ting)?|lowers?|lowered) "
                         r"(?:\w+ ){0,3}price targets?)\b",
    "merger": r"\b(?:acquisitions?|acquir(?:e[sd]?|ing)|merg(?:er[s]?|e[sd]?|ing)|buyout|takeover)\b",
    "legal_regulatory": r"\b(?:lawsuits?|regulators?|sec filings?|sec investigation|"
                        r"antitrust|subpoena|settlement|court ruling)\b",
    "product_release": r"\b(?:launch(?:es|ed|ing)?|unveil(?:s|ed|ing)?|product recall|preorders?)\b",
    "management": r"\b(?:ceo|cfo|chief executive|executive departure|resign(?:s|ed|ation)?)\b",
    "macro": r"\b(?:federal reserve|fomc|rate (?:hike|cut)|tariffs?|trade war|jobs report|inflation|cpi)\b",
    "rumor": r"\b(?:rumou?rs?|rumou?red|unconfirmed|speculation)\b",
    "price_move": r"\b(?:rall(?:y|ies|ied)|plung(?:e[sd]?|ing)|surge[sd]?|gap(?:s|ped|ping)? "
                  r"(?:up|down)|sell[- ]?off|hit(?:s|ting)? (?:a )?new (?:high|low))\b",
    "options": r"\b(?:call options?|put options?|option(?:s)? (?:volume|activity|expiration)|"
               r"implied volatility|short squeeze)\b",
}
MATCHERS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in PATTERNS.values())


def event_flags(text):
    return tuple(bool(pattern.search(text)) for pattern in MATCHERS)


def build_events(cfg, store):
    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    data = ForecastDataset(directory, "train", verify=True)
    source = data.manifest["spec"]
    arrays = data.arrays
    counts = arrays["bin_counts"]
    signature = data.manifest["signature"]
    output = directory / "events"
    if output.exists():
        _, feature_signature = load_bin_features(directory, "events", signature, len(counts))
        return {"path": str(output), "signature": feature_signature, "features": list(PATTERNS)}

    dataset = source["dataset_id"]
    imported = require_manifest(store, dataset, "tweets")
    if cfg["data"]["dataset_id"] != dataset or imported["signature"] != source["tweet_import"]:
        raise ValueError("The stored tweets must match the dataset export")
    if isinstance(store, SQLiteStore) and cfg["storage"].get("sqlite_warm_cache", False):
        store.warm_file_cache()
    tickers = source["tickers"]
    width, remainder = divmod(len(counts), len(tickers))
    if remainder:
        raise ValueError("Dataset bin layout does not match its ticker list")

    fractions = np.zeros((len(counts), len(PATTERNS)), dtype=np.float64)
    for index, ticker in enumerate(tickers):
        bins = slice(index * width, (index + 1) * width)
        observed = np.zeros(width, dtype=np.int64)
        LOG.info("Extracting event mentions for %s", ticker)
        for positions, texts in iter_bin_tweet_texts(cfg, store, ticker, arrays["bin_starts"][bins],
                                                      arrays["bin_ends"][bins]):
            flags = np.asarray([event_flags(text) for text in texts])
            np.add.at(fractions[bins], positions, flags)
            np.add.at(observed, positions, 1)
        if not np.array_equal(observed, counts[bins]):
            raise ValueError(f"Event text counts do not match the exported bins for {ticker}")
        fractions[bins] /= np.maximum(observed[:, None], 1)
    return save_bin_features(data, "events", fractions, {
        "features": list(PATTERNS), "patterns": PATTERNS, "tweet_import": source["tweet_import"],
        "aggregation": "fraction_of_bin_tweets_matching_each_pattern",
    })
