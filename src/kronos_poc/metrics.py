from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_predictions(frame: pd.DataFrame, *, include_token_losses=True):
    if frame.empty:
        raise ValueError("No predictions to evaluate")
    values = frame.copy()
    values["return_abs_error"] = abs(values.predicted_return - values.actual_return)
    values["return_squared_error"] = (values.predicted_return - values.actual_return) ** 2
    values["persistence_abs_error"] = abs(values.actual_return)
    values["close_abs_error"] = abs(values.predicted_close - values.actual_close)
    token_metrics = ("token_ce", "coarse_ce", "fine_ce") if include_token_losses else ()
    by_stock = {}
    for ticker, group in values.groupby("ticker", sort=True):
        directional = group[group.actual_return != 0]
        by_stock[ticker] = {
            "samples": len(group), **{name: float(group[name].mean()) for name in token_metrics},
            "return_mae": float(group.return_abs_error.mean()),
            "return_rmse": float(np.sqrt(group.return_squared_error.mean())),
            "persistence_return_mae": float(group.persistence_abs_error.mean()),
            "close_mae": float(group.close_abs_error.mean()),
            "directional_accuracy": (float((np.sign(directional.predicted_return) ==
                                             np.sign(directional.actual_return)).mean())
                                     if len(directional) else None),
            "directional_samples": len(directional),
        }
    macro = {name: float(np.mean([row[name] for row in by_stock.values()]))
             for name in (*token_metrics, "return_mae", "return_rmse",
                          "persistence_return_mae", "close_mae")}
    directional = [row["directional_accuracy"] for row in by_stock.values()
                   if row["directional_accuracy"] is not None]
    macro["directional_accuracy"] = float(np.mean(directional)) if directional else None
    correlations = []
    for _, group in values.groupby("cutoff_us", sort=True):
        if group.ticker.nunique() < 3:
            continue
        predicted = group.predicted_return.rank(method="average").to_numpy()
        actual = group.actual_return.rank(method="average").to_numpy()
        if np.ptp(predicted) and np.ptp(actual):
            correlations.append(float(np.corrcoef(predicted, actual)[0, 1]))
    return {"samples": len(values), "stocks": len(by_stock), "macro": macro, "by_stock": by_stock,
            "rank_ic": float(np.mean(correlations)) if correlations else None,
            "rank_ic_cutoffs": len(correlations), "return_unit": "fraction (multiply by 10000 for basis points)",
            **({"loss_definition": "mean coarse/fine CE at final position; fine conditioned on sampled coarse"}
               if include_token_losses else {}),
            "direction_definition": "sign agreement, excluding zero actual returns",
            "uncertainty_note": "Overlapping windows are dependent; sample count is not independent evidence"}


def compare_predictions(market_path, tweet_path, *, baseline_arm="market", candidate_arm="tweets"):
    baseline, candidate = pd.read_csv(market_path), pd.read_csv(tweet_path)
    if not baseline.arm.eq(baseline_arm).all() or not candidate.arm.eq(candidate_arm).all():
        raise ValueError(f"Expected a {baseline_arm}-arm CSV followed by a {candidate_arm}-arm CSV")
    identity = ["ticker", "cutoff_us", "target_end_us"]
    if baseline.duplicated(identity).any() or candidate.duplicated(identity).any():
        raise ValueError("Duplicate forecast origins in prediction files")
    joined = baseline.merge(candidate, on=identity, suffixes=("_baseline", "_candidate"), how="outer", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("The experiment arms do not contain identical forecast origins")
    if not np.allclose(joined.actual_return_baseline, joined.actual_return_candidate, rtol=0, atol=1e-12):
        raise ValueError("Ground-truth returns differ between prediction files")
    for column in ("dataset_signature", "evaluation_signature", "training_seed", "initialization"):
        left, right = column + "_baseline", column + "_candidate"
        if left not in joined or right not in joined or not joined[left].eq(joined[right]).all():
            raise ValueError(f"Mismatched {column}; use the same dataset and evaluation settings")
    per_stock = {}
    for ticker, group in joined.groupby("ticker"):
        baseline_error = abs(group.predicted_return_baseline - group.actual_return_baseline)
        candidate_error = abs(group.predicted_return_candidate - group.actual_return_candidate)
        per_stock[ticker] = {
            "token_ce_delta": float((group.token_ce_candidate - group.token_ce_baseline).mean()),
            "return_mae_delta": float((candidate_error - baseline_error).mean()),
            "samples": len(group),
        }
    return {"baseline_arm": baseline_arm, "candidate_arm": candidate_arm,
            "paired_samples": len(joined), "by_stock": per_stock,
            "macro_token_ce_delta": float(np.mean([r["token_ce_delta"] for r in per_stock.values()])),
            "macro_return_mae_delta": float(np.mean([r["return_mae_delta"] for r in per_stock.values()])),
            "interpretation": f"Negative deltas favor {candidate_arm}. The paired differences are descriptive."}
