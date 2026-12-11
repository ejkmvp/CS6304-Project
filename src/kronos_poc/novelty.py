from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from .config import resolve_path
from .events import PATTERNS
from .lexical import load_lexical
from .prepare import ForecastDataset, load_bin_features, save_bin_features
from .text_swap import COUNT_RATIO, LOOKBACK_DAYS, matched_text_sources

LOG = logging.getLogger(__name__)
REFERENCE_SEEDS = (102, 103, 104, 105, 106)
FEATURES = ("average_word_distance", "nearest_word_distance",
            *(f"change_in_{name}" for name in PATTERNS), "reference_count")


def _novelty_features(words, events, matches):
    bins = np.arange(words.shape[0])
    reference_count = np.zeros(len(bins))
    similarities = np.zeros(len(bins))
    closest = np.zeros(len(bins))
    expected_events = np.zeros_like(events, dtype=np.float64)
    usable_words = np.asarray(words.getnnz(axis=1) > 0)
    for i, donor in enumerate(matches):
        valid = (donor != bins) & np.all(matches[:i] != donor, axis=0)
        score = np.asarray(words[valid].multiply(words[donor[valid]]).sum(axis=1)).ravel()
        score = np.clip(score, 0, 1)
        similarities[valid] += score
        closest[valid] = np.maximum(closest[valid], score)
        expected_events[valid] += events[donor[valid]]
        reference_count[valid] += 1
    available = reference_count > 0
    average = similarities / np.maximum(reference_count, 1)
    typical_events = expected_events / np.maximum(reference_count, 1)[:, None]
    return np.column_stack((np.where(available & usable_words, 1 - average, 0.0),
                            np.where(available & usable_words, 1 - closest, 0.0),
                            np.where(available[:, None], events - typical_events, 0.0),
                            reference_count))


def build_novelty(cfg):
    from sklearn.preprocessing import normalize

    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    data = ForecastDataset(directory, "train", verify=True)
    counts = data.arrays["bin_counts"]
    signature = data.manifest["signature"]
    output = directory / "novelty"
    if output.exists():
        _, feature_signature = load_bin_features(directory, "novelty", signature, len(counts))
        return {"path": str(output), "signature": feature_signature, "features": list(FEATURES)}
    lexical, lexical_signature = load_lexical(data)
    events, event_signature = load_bin_features(directory, "events", signature, len(counts))
    words = normalize(lexical, copy=False)
    all_windows = SimpleNamespace(arrays=data.arrays, manifest=data.manifest,
                                  indices=np.arange(len(data.arrays["social_index"])))
    LOG.info("Comparing tweet bins to earlier bins matched by stock, local time and activity")
    matches = np.stack([matched_text_sources(all_windows, seed) for seed in REFERENCE_SEEDS])
    features = _novelty_features(words, events, matches)
    return save_bin_features(data, "novelty", features, {
        "features": list(FEATURES), "lexical_signature": lexical_signature, "event_signature": event_signature,
        "reference_seeds": list(REFERENCE_SEEDS), "lookback_days": LOOKBACK_DAYS, "maximum_count_ratio": COUNT_RATIO,
    })
