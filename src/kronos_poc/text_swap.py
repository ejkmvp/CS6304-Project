from __future__ import annotations

import copy
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

from .config import TEXT_FEATURE_ARMS, write_json
from .engine import _evaluation_indices, _restore_checkpoint, evaluate_model
from .kronos_backend import load_pinned_tokenizer

LOG = logging.getLogger(__name__)
LOOKBACK_DAYS = 28
COUNT_RATIO = 2


def matched_text_sources(data, seed, *, eligible_bins=None):
    arrays = data.arrays
    counts = arrays["bin_counts"]
    spec = data.manifest["spec"]
    bins_per_ticker, remainder = divmod(len(counts), len(spec["tickers"]))
    if remainder:
        raise ValueError("Dataset bin layout does not match its ticker list")
    ends = arrays["bin_ends"]
    local = pd.to_datetime(ends, unit="us", utc=True).tz_convert(spec["market"]["timezone"])
    days = local.tz_localize(None).to_numpy().astype("datetime64[D]").astype(np.int64)
    minute = local.hour.to_numpy() * 60 + local.minute.to_numpy()
    durations = ends - arrays["bin_starts"]
    kinds = arrays["bin_kinds"]
    is_target = np.zeros(len(counts), dtype=bool)
    is_target[arrays["social_index"][data.indices]] = True
    sources = np.arange(len(counts))
    rng = np.random.default_rng(seed)
    eligible = counts > 0 if eligible_bins is None else (counts > 0) & eligible_bins

    for start in range(0, len(counts), bins_per_ticker):
        groups = defaultdict(list)
        for slot in np.flatnonzero(eligible[start:start + bins_per_ticker]) + start:
            groups[kinds[slot], minute[slot], durations[slot]].append(slot)
        for slots in groups.values():
            slots = np.asarray(slots)
            slot_days = days[slots]
            targets = slots[is_target[slots]]
            starts = np.searchsorted(slot_days, days[targets] - LOOKBACK_DAYS)
            stops = np.searchsorted(slot_days, days[targets])
            for target, first, stop in zip(targets, starts, stops):
                candidates = slots[first:stop]
                similar = ((counts[candidates] * COUNT_RATIO >= counts[target]) &
                           (counts[candidates] <= counts[target] * COUNT_RATIO))
                candidates = candidates[similar]
                if len(candidates):
                    sources[target] = rng.choice(candidates)
    return sources


def evaluate_text_swap(cfg, checkpoint, split="validation", *, swap_seed=42):
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    run = payload["run"]
    if run["arm"] not in ("tweets", *TEXT_FEATURE_ARMS):
        raise ValueError("Text swap requires a checkpoint from tweets, sentiment, or tfidf")
    model, data, device = _restore_checkpoint(cfg, payload, split)
    swapped = copy.copy(data)
    swapped.pooled_text_sources = matched_text_sources(data, swap_seed)

    selection = _evaluation_indices(data, cfg)
    indices = data.indices[selection.indices] if isinstance(selection, Subset) else data.indices
    slots = data.arrays["social_index"][indices]
    unique_slots = np.unique(slots)
    replaced = swapped.pooled_text_sources != np.arange(len(swapped.pooled_text_sources))
    swaps_per_sample = replaced[slots].sum(axis=1)
    matched_bins = int(replaced[unique_slots].sum())
    populated_bins = int(np.count_nonzero(data.arrays["bin_counts"][unique_slots]))
    if not matched_bins:
        raise ValueError("No populated bins have an earlier-day text match in the selected forecasts")

    tokenizer = load_pinned_tokenizer(cfg, data.manifest["spec"]["kronos"])
    tokenizer = tokenizer.to(device).eval().requires_grad_(False)
    LOG.info("Evaluating aligned text for %d forecast windows", len(indices))
    aligned, aligned_frame = evaluate_model(model, tokenizer, data, cfg, device)
    LOG.info("Evaluating swapped text with %d/%d populated bins matched", matched_bins, populated_bins)
    control, control_frame = evaluate_model(model, tokenizer, swapped, cfg, device)

    keys = ["ticker", "cutoff_us", "target_end_us", "actual_return"]
    if not aligned_frame[keys].equals(control_frame[keys]):
        raise ValueError("Aligned and swapped evaluations must have identical forecast origins and returns")
    pairs = aligned_frame[keys].copy()
    for name in ("token_ce", "predicted_return"):
        pairs[f"aligned_{name}"] = aligned_frame[name]
        pairs[f"swapped_{name}"] = control_frame[name]
    pairs["swapped_bins"] = swaps_per_sample
    signature = aligned["evaluation_signature"]
    tag = f"{checkpoint.stem}-{split}-{signature[:12]}-s{swap_seed}"
    predictions = checkpoint.parent / f"text-swap-pairs-{tag}.csv"
    report = checkpoint.parent / f"text-swap-metrics-{tag}.json"
    pairs.to_csv(predictions, index=False)
    summary = {
        "run_id": run["run_id"], "arm": run["arm"], "checkpoint_epoch": payload["epoch"], "split": split,
        "dataset_signature": data.manifest["signature"], "evaluation_signature": signature,
        "swap_seed": swap_seed, "paired_samples": len(indices), "populated_bins": populated_bins,
        "matched_bins": matched_bins, "samples_with_swap": int(np.count_nonzero(swaps_per_sample)),
        "matching": {"lookback_calendar_days": LOOKBACK_DAYS, "maximum_count_ratio": COUNT_RATIO,
                     "same": ["ticker", "local_end_minute", "bin_kind", "bin_duration"]},
        "aligned": aligned, "swapped": control,
        "swapped_minus_aligned": {
            "token_ce": control["macro"]["token_ce"] - aligned["macro"]["token_ce"],
            "return_mae_bp": 10_000 * (control["macro"]["return_mae"] - aligned["macro"]["return_mae"]),
        },
        "predictions_path": str(predictions), "metrics_path": str(report),
    }
    write_json(report, summary)
    return summary
