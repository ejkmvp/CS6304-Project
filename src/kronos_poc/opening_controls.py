from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import resolve_path, write_json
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
from .opening_quotes import PREOPEN_MINUTES, _load_opening_quotes, _opening_panel, _quote_weight
from .prepare import MINUTE_US, ForecastDataset
from .storage import key
from .text_swap import matched_text_sources

LOG = logging.getLogger(__name__)


def _premarket_window(ends, values, cutoff, previous_close):
    first = np.searchsorted(ends, cutoff - PREOPEN_MINUTES * MINUTE_US, side="right")
    stop = np.searchsorted(ends, cutoff, side="right")
    if first == stop:
        return np.full(5, np.nan), -1
    bars = values[first:stop]
    last_end = ends[stop - 1]
    features = np.array([
        BASIS_POINTS * (bars[-1, 3] / previous_close - 1),
        BASIS_POINTS * (bars[:, 1].max() - bars[:, 2].min()) / previous_close,
        np.log1p(bars[:, 4].sum()), len(bars), (cutoff - last_end) / MINUTE_US,
    ])
    return features, last_end


def _premarket_features(data, store, panel, indices):
    spec = data.manifest["spec"]
    result = np.empty((len(indices), 5))
    last_end = np.full(len(indices), -1, dtype=np.int64)
    arrays = panel.arrays
    for code, stock in enumerate(spec["tickers"]):
        bars = [json.loads(row[b"meta:json"]) for _, row in
                store.scan_prefix("bars", key(spec["dataset_id"], stock, ""), columns=[b"meta:json"])]
        ordered = sorted(bars, key=lambda bar: bar["end_us"])
        ends = np.array([bar["end_us"] for bar in ordered])
        values = np.array([bar["values"][:5] for bar in ordered])
        for position in np.flatnonzero(arrays["ticker"][indices] == code):
            idx = indices[position]
            result[position], last_end[position] = _premarket_window(
                ends, values, arrays["cutoff_us"][idx], arrays["last_close"][idx],
            )
    return result, last_end


def study_opening_controls(cfg, store, split):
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
    premarket, last_end = _premarket_features(data, store, panel, indices)
    latest = np.nan_to_num(premarket[:, 0], nan=0.0)
    overnight = slots[:, -1]
    x = np.column_stack((x, premarket, np.log1p(activity[overnight]), np.log1p(reported[overnight])))
    opens = arrays["target"][indices, 0]
    closes = arrays["target"][indices, 3]
    prior = arrays["last_close"][indices]
    opening_gap = BASIS_POINTS * (opens / prior - 1)
    y_preopen = BASIS_POINTS * (closes / prior - 1)
    y_postopen = BASIS_POINTS * (closes / opens - 1)
    n_train = len(training)
    fit, evaluate = slice(None, n_train), slice(n_train, None)
    train_days = stamps[fit].tz_localize(None).to_numpy().astype("datetime64[D]")
    source = overnight[evaluate]
    present = reported[source] > 0
    match_panel = SimpleNamespace(arrays={**arrays, "bin_counts": activity}, manifest=data.manifest, indices=score)
    donors = [matched_text_sources(match_panel, seed, eligible_bins=reported > 0)[source] for seed in SWAP_SEEDS]
    stock = np.array(data.manifest["spec"]["tickers"])[arrays["ticker"][score]]
    weeks = stamps[evaluate].tz_localize(None).to_period("W-FRI")
    outcomes = {}
    outputs = {
        "ticker": stock, "cutoff_us": arrays["cutoff_us"][score], "target_end_us": arrays["target_end_us"][score],
        "premarket_bar_end_us": last_end[evaluate], "premarket_return_bp": latest[evaluate],
        "opening_gap_bp": opening_gap[evaluate], "quote_bp": quotes[source], "quote_count": reported[source],
    }
    tasks = (("preopen", x, y_preopen, latest), ("postopen", np.column_stack((x, opening_gap)), y_postopen,
                                              np.zeros_like(latest)))
    for name, features, target, anchor in tasks:
        LOG.info("Fitting %s forecast with shared premarket inputs", name)
        with threadpool_limits(limits=4):
            residual = target[fit] - anchor[fit]
            base_update, = _forecast("return", features[fit], residual, [features[evaluate]])
            fitted, oof_update = _walk_forward_forecasts("return", features[fit], residual, train_days)
        base = anchor[evaluate] + base_update
        oof = anchor[fit][fitted] + oof_update
        calibration = overnight[fit][fitted]
        if name == "preopen":
            train_update = quotes[calibration] - oof
            text_updates = [quotes[bins] - base for bins in [source, *donors]]
            lower = 0.0
        else:
            train_update = (quotes[calibration] - opening_gap[fit][fitted]) / (opens[fit][fitted] / prior[fit][fitted])
            text_updates = [(quotes[bins] - opening_gap[evaluate]) / (opens[evaluate] / prior[evaluate])
                            for bins in [source, *donors]]
            lower = -1.0
        weight = _quote_weight(target[fit][fitted], oof, oof + train_update, reported[calibration] > 0, minimum=lower)
        aligned, *swapped = [base + weight * np.where(present, update, 0.0) for update in text_updates]
        actual = target[evaluate]
        errors = {
            "price_persistence": abs(anchor[evaluate] - actual), "market_activity_count": abs(base - actual),
            "aligned": abs(aligned - actual), "borrowed": abs(np.stack(swapped) - actual).mean(axis=0),
        }
        outcomes[name] = {
            "quote_weight": weight, "mae_bp": {key: _macro(value, stock) for key, value in errors.items()},
            "mae_where_quoted_bp": {key: _macro(value[present], stock[present]) if present.any() else None
                                   for key, value in errors.items()},
            "text_minus": {key: _paired_delta(errors["aligned"], errors[key], stock, weeks)
                           for key in ("price_persistence", "market_activity_count", "borrowed")},
        }
        outputs.update({f"actual_{name}_bp": actual, f"base_{name}_bp": base, f"aligned_{name}_bp": aligned})
        outputs.update({f"swap{seed}_{name}_bp": value for seed, value in zip(SWAP_SEEDS, swapped)})

    root = resolve_path(cfg, cfg["training"]["output_dir"]) / "content-study"
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = root / f"{tag}-opening-controls-{split}-{uuid.uuid4().hex[:6]}"
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(outputs).to_csv(output / "predictions.csv", index=False)
    report = {
        "variant": "opening-controls", "split": split, "train_samples": n_train, "score_samples": len(score),
        "dataset_signature": data.manifest["signature"], "feature_signature": feature_signature,
        "premarket_coverage": int(np.count_nonzero(last_end[evaluate] >= 0)),
        "quotes_available": int(present.sum()), "swap_seeds": list(SWAP_SEEDS),
        "matched_quotes": [int(np.count_nonzero(bins != source)) for bins in donors],
        "outcomes": outcomes, "output": str(output),
    }
    write_json(output / "metrics.json", report)
    return report
