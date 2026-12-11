from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import resolve_path, write_json
from .prepare import MINUTE_US, ForecastDataset
from .storage import key, require_manifest
from .text_swap import matched_text_sources

LOG = logging.getLogger(__name__)
SWAP_SEEDS = (42, 43, 44)
BASIS_POINTS = 10_000


def _market_bars(data, store):
    spec = data.manifest["spec"]
    dataset = spec["dataset_id"]
    if require_manifest(store, dataset, "bars")["signature"] != spec["bar_import"]:
        raise ValueError("Stored bars must match the dataset export")
    ends = data.arrays["bin_ends"]
    starts = data.arrays["bin_starts"]
    kinds = data.arrays["bin_kinds"]
    width, remainder = divmod(len(ends), len(spec["tickers"]))
    if remainder:
        raise ValueError("Dataset bin layout does not match its ticker list")
    bars = np.full((len(ends), 5), np.nan)
    for ticker_index, ticker in enumerate(spec["tickers"]):
        offset = ticker_index * width
        local_ends = ends[offset:offset + width]
        for _, row in store.scan_prefix("bars", key(dataset, ticker, ""), columns=[b"meta:json"]):
            bar = json.loads(row[b"meta:json"])
            position = int(np.searchsorted(local_ends, bar["end_us"]))
            slot = offset + position
            if (position < width and ends[slot] == bar["end_us"]
                    and starts[slot] == bar["start_us"] and kinds[slot] == 0):
                bars[slot] = bar["values"][:5]
    return bars


def _baseline_and_windows(data, bars, indices):
    arrays = data.arrays
    spec = data.manifest["spec"]
    slots = arrays["social_index"][indices]
    counts = arrays["bin_counts"][slots]
    age = arrays["cutoff_us"][indices, None] - arrays["bin_ends"][slots]
    if (age < 0).any():
        raise ValueError("A feature window extends beyond its forecast cutoff")
    regular = arrays["bin_kinds"][slots] == 0
    lookback = spec["preprocessing"]["lookback_bars"]
    history = bars[slots[:, :lookback]]
    opn, high, low, close, volume = history.transpose(2, 0, 1)
    if not np.isfinite(history).all() or not np.array_equal(close[:, -1], arrays["last_close"][indices]):
        raise ValueError("Historical bars must match the exported forecast windows")
    history_range = BASIS_POINTS * (high - low) / close
    history_body = BASIS_POINTS * np.log(close / opn)
    history_volume = np.log1p(volume)
    stamps = pd.to_datetime(arrays["cutoff_us"][indices], unit="us", utc=True).tz_convert(spec["market"]["timezone"])
    ticker_flags = np.eye(len(spec["tickers"]))[arrays["ticker"][indices]]
    x = [ticker_flags, stamps.hour * 60 + stamps.minute, stamps.dayofweek,
         np.log(close[:, -1]), np.log1p(counts), np.log1p(age / MINUTE_US)]
    windows = (regular & (age == 0), regular & (age < 60 * MINUTE_US),
               regular & (age < 240 * MINUTE_US), ~regular)
    for width in (1, 4, 12, lookback):
        x.extend((np.log1p(history_range[:, -width:].mean(axis=1)), history_body[:, -width:].mean(axis=1),
                  np.abs(history_body[:, -width:]).mean(axis=1), history_volume[:, -width:].mean(axis=1)))
    for window in windows:
        x.append(np.log1p((counts * window).sum(axis=1)))
    return np.column_stack(x), slots, counts, windows, stamps


def _pool_features(values, slots, counts, windows):
    vectors = values[slots]
    pooled = []
    for mask in windows:
        weights = counts * mask
        total = weights.sum(axis=1, keepdims=True)
        # The original bin counts apply to both aligned and borrowed text.
        means = np.einsum("ij,ijk->ik", weights, vectors, dtype=np.float64) / np.maximum(total, 1)
        pooled.append(means)
    return np.concatenate(pooled, axis=1)


def _macro(values, tickers):
    return float(pd.Series(values).groupby(tickers).mean().mean())


def _paired_delta(loss, baseline, tickers, weeks, *, unit="bp"):
    frame = pd.DataFrame({"ticker": tickers, "week": weeks, "delta": loss - baseline})
    by_stock = frame.groupby("ticker")["delta"].mean()
    blocks = frame.groupby(["week", "ticker"])["delta"].agg(["sum", "size"])
    sums = blocks["sum"].unstack(fill_value=0).to_numpy()
    counts = blocks["size"].unstack(fill_value=0).to_numpy()
    n_weeks = len(blocks.index.unique("week"))
    draws = np.random.default_rng(42).multinomial(n_weeks, np.full(n_weeks, 1 / n_weeks), size=10_000)
    sampled = ((draws @ sums) / (draws @ counts)).mean(axis=1)
    return {f"delta_{unit}": float(by_stock.mean()),
            "week_block_95": np.quantile(sampled, [0.025, 0.975]).tolist(),
            "trading_weeks": n_weeks, f"by_stock_{unit}": by_stock.to_dict()}


def _forecast(target, train_x, train_y, score_inputs):
    from sklearn.ensemble import HistGradientBoostingRegressor

    is_range = target == "range"
    predict_magnitude = target in ("range", "volume")
    model = HistGradientBoostingRegressor(
        loss="absolute_error", early_stopping=False, random_state=42, l2_regularization=2,
        max_iter=160 if predict_magnitude else 80, max_leaf_nodes=15 if predict_magnitude else 7,
        learning_rate=0.06 if predict_magnitude else 0.03, min_samples_leaf=60 if predict_magnitude else 160,
    )
    model.fit(train_x, np.log1p(train_y) if is_range else train_y)
    predictions = [model.predict(x) for x in score_inputs]
    return [np.expm1(x) for x in predictions] if is_range else predictions


def _walk_forward_forecasts(target, x, actual, days):
    blocks = np.array_split(np.unique(days), 4)
    if not len(blocks[-1]):
        raise ValueError("Walk-forward forecasts require at least four training days")
    predicted = np.zeros(len(actual))
    fitted = days >= blocks[1][0]
    for block in blocks[1:]:
        prior = days < block[0]
        current = (days >= block[0]) & (days <= block[-1])
        predicted[current], = _forecast(target, x[prior], actual[prior], [x[current]])
    return fitted, predicted[fitted]


def _lexical_correction(target, x, actual, days, train_words, score_words, base):
    from sklearn.linear_model import Ridge

    fitted, predicted = _walk_forward_forecasts(target, x, actual, days)
    is_range = target == "range"
    residual = (np.log1p(actual[fitted]) - np.log1p(predicted) if is_range
                else actual[fitted] - predicted)
    residual = np.clip(residual, *np.quantile(residual, [0.01, 0.99]))
    correction = Ridge(alpha=25, fit_intercept=False, solver="lsqr", tol=1e-4)
    correction.fit(train_words[fitted], residual - np.median(residual))
    updates = [correction.predict(words) for words in score_words]
    if is_range:
        return [np.expm1(np.maximum(0.0, np.log1p(base) + update)) for update in updates]
    return [base + update for update in updates]


def study_text(cfg, store, feature_arm, split):
    from threadpoolctl import threadpool_limits

    from .lexical import load_lexical, pool_words

    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    lexical = feature_arm == "lexical"
    support_channel = feature_arm in ("novelty", "stance")
    data = ForecastDataset(directory, split, verify=True, feature_arm=None if lexical else feature_arm)
    arrays = data.arrays
    training = np.flatnonzero(arrays["split"] == 0)
    score = data.indices
    if not len(training) or not len(score):
        raise ValueError("The training and scoring splits must have forecast windows")
    indices = np.concatenate((training, score))
    x, slots, counts, windows, stamps = _baseline_and_windows(data, _market_bars(data, store), indices)
    n_train = len(training)
    eligible = None
    if lexical:
        values, feature_signature = load_lexical(data)
        train_words = pool_words(values, slots[:n_train], counts[:n_train], windows[1][:n_train])
        text = pool_words(values, slots[n_train:], counts[n_train:], windows[1][n_train:])
    else:
        values, feature_signature = arrays[f"bin_{feature_arm}"], data.feature_signature
        if feature_arm == "stance":
            manifest = json.loads((directory / "stance" / "manifest.json").read_text(encoding="utf-8"))
            spec = manifest["spec"]
            no_stance = np.float32(-spec["mean"][-1] / spec["scale"][-1])
            eligible = (arrays["bin_counts"] > 0) & (values[:, -1] > no_stance)
        if support_channel:
            x = np.column_stack((x, _pool_features(values[:, -1:], slots, counts, windows)))
            values = values[:, :-1]
        text = _pool_features(values, slots, counts, windows)
        x_text = np.column_stack((x, text))
    swapped = []
    matched_bins = []
    score_slots = slots[n_train:]
    used = np.unique(score_slots[windows[1][n_train:]] if lexical else score_slots)
    if eligible is not None:
        used = used[eligible[used]]
    for seed in SWAP_SEEDS:
        sources = matched_text_sources(data, seed, eligible_bins=eligible)
        matched_bins.append(int(np.count_nonzero(sources[used] != used)))
        if lexical:
            swapped.append(pool_words(values, sources[score_slots], counts[n_train:], windows[1][n_train:]))
        else:
            control = _pool_features(values, sources[score_slots], counts[n_train:], [w[n_train:] for w in windows])
            swapped.append(np.column_stack((x[n_train:], control)))

    labels = arrays["target"][indices]
    previous_close = arrays["last_close"][indices]
    tickers = np.array(data.manifest["spec"]["tickers"])[arrays["ticker"][score]]
    keys = {"ticker": tickers, "cutoff_us": arrays["cutoff_us"][score],
            "target_end_us": arrays["target_end_us"][score]}
    targets = {"return": BASIS_POINTS * (labels[:, 3] / previous_close - 1),
               "range": BASIS_POINTS * (labels[:, 1] - labels[:, 2]) / previous_close}
    if support_channel:
        targets["volume"] = np.log1p(labels[:, 4])
    weeks = stamps[n_train:].tz_localize(None).to_period("W-FRI")
    training_days = stamps[:n_train].tz_localize(None).to_numpy().astype("datetime64[D]")
    metrics = {}
    with threadpool_limits(limits=4):
        for target, y in targets.items():
            LOG.info("Fitting %s models using %s text features", target, feature_arm)
            actual = y[n_train:]
            unit = "log_shares" if target == "volume" else "bp"
            base, = _forecast(target, x[:n_train], y[:n_train], [x[n_train:]])
            if lexical:
                aligned, *controls = _lexical_correction(target, x[:n_train], y[:n_train], training_days,
                                                         train_words, [text, *swapped], base)
            else:
                aligned, *controls = _forecast(target, x_text[:n_train], y[:n_train], [x_text[n_train:], *swapped])
            base_error, text_error = np.abs(base - actual), np.abs(aligned - actual)
            control_error = np.abs(np.stack(controls) - actual).mean(axis=0)
            metrics[target] = {
                f"activity_mae_{unit}": _macro(base_error, tickers),
                f"text_mae_{unit}": _macro(text_error, tickers),
                f"swapped_text_mae_{unit}": _macro(control_error, tickers),
                "text_minus_activity": _paired_delta(text_error, base_error, tickers, weeks, unit=unit),
                "text_minus_swapped": _paired_delta(text_error, control_error, tickers, weeks, unit=unit),
            }
            if target == "return":
                metrics[target]["zero_mae_bp"] = _macro(np.abs(actual), tickers)
            keys.update({f"actual_{target}_{unit}": actual, f"activity_{target}_{unit}": base,
                         f"text_{target}_{unit}": aligned})
            keys.update({f"swap{seed}_{target}_{unit}": prediction for seed, prediction in zip(SWAP_SEEDS, controls)})

    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = resolve_path(cfg, cfg["training"]["output_dir"]) / "content-study"
    output = output / f"{tag}-{feature_arm}-{split}-{uuid.uuid4().hex[:6]}"
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(keys).to_csv(output / "predictions.csv", index=False)
    result = {
        "variant": feature_arm, "split": split, "train_samples": n_train, "score_samples": len(score),
        "dataset_signature": data.manifest["signature"], "feature_signature": feature_signature,
        "swap_seeds": list(SWAP_SEEDS), "matched_bins": matched_bins,
        "populated_bins": int(np.count_nonzero(arrays["bin_counts"][used])), "outcomes": metrics,
        "output": str(output),
    }
    write_json(output / "metrics.json", result)
    return result
