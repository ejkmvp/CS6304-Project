from __future__ import annotations

import hashlib
import io
import logging
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import resolve_path, write_json
from .engine import _autocast, _checkpoint, _optimizer, _restore_checkpoint, _to_device
from .metrics import summarize_predictions
from .prepare import ForecastDataset

LOG = logging.getLogger(__name__)
BASIS_POINTS = 10_000


@torch.no_grad()
def _features(cfg, dataset, model, device):
    LOG.info("Extracting frozen Kronos features for %s (%d windows)", dataset.split_name, len(dataset))
    names = ("x_coarse", "x_fine", "stamps")
    if model.fusion is not None:
        names += ("social_counts", "social_kind", "social_time")
        if model.tweet_pooling is not None:
            names += ("tweet_vectors", "tweet_mask")
        else:
            names += (dataset.feature_arm or "social",)
    loader = DataLoader(dataset, batch_size=cfg["evaluation"]["batch_size"], shuffle=False,
                        num_workers=cfg["training"]["num_workers"], pin_memory=device.type == "cuda")
    features = []
    for batch in loader:
        inputs = _to_device({name: batch[name] for name in names}, device)
        with _autocast(device, cfg["training"]["precision"]):
            context = model.context(inputs)
        features.append(context[:, -1].float().cpu())
    return torch.cat(features)


def _returns(dataset):
    return dataset.arrays["target"][dataset.indices, 3] / dataset.arrays["last_close"][dataset.indices] - 1.0


def _fit_head(cfg, train, validation, train_features, validation_features, device, seed):
    tc = cfg["training"]
    features = train_features.to(device)
    val_features = validation_features.to(device)
    targets = torch.as_tensor(_returns(train) * BASIS_POINTS, dtype=torch.float32, device=device)
    val_targets = torch.as_tensor(_returns(validation) * BASIS_POINTS, dtype=torch.float32, device=device)
    tickers = validation.arrays["ticker"][validation.indices]
    _, groups, counts = np.unique(tickers, return_inverse=True, return_counts=True)
    val_weights = torch.as_tensor(1.0 / (len(counts) * counts[groups]), dtype=torch.float32, device=device)

    head = torch.nn.Linear(features.shape[-1], 1).to(device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = _optimizer(head, cfg)
    rng = torch.Generator(device=device).manual_seed(seed)
    best, best_state, history = float("inf"), None, []
    for epoch in range(1, tc["epochs"] + 1):
        order = torch.randperm(len(features), device=device, generator=rng)
        total = torch.zeros((), device=device)
        for indices in order.split(tc["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = (head(features[indices]).squeeze(-1) - targets[indices]).abs().mean()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        with torch.no_grad():
            train_mae = (total / len(features)).item()
            val_mae = ((head(val_features).squeeze(-1) - val_targets).abs() * val_weights).sum().item()
        if not np.isfinite([train_mae, val_mae]).all():
            raise FloatingPointError(f"Non-finite return probe MAE at epoch {epoch}")
        history.append({"epoch": epoch, "train_return_mae_bp": train_mae, "validation_return_mae_bp": val_mae})
        LOG.info("Return probe epoch %d: train MAE %.4f bp, validation MAE %.4f bp", epoch, train_mae, val_mae)
        if val_mae < best:
            best = val_mae
            best_state = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}

    head.load_state_dict(best_state)
    with torch.no_grad():
        returns = head(val_features).squeeze(-1).to(torch.float64).cpu().numpy() / BASIS_POINTS
    return best_state, history, returns


def train_return_probe(cfg, checkpoint, backbone_factory=None):
    started = time.perf_counter()
    checkpoint = Path(checkpoint).resolve()
    contents = checkpoint.read_bytes()
    source_hash = hashlib.sha256(contents).hexdigest()
    payload = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
    model, validation, device = _restore_checkpoint(cfg, payload, "validation", backbone_factory)
    run = payload["run"]
    train = ForecastDataset(validation.directory, "train", include_tweet_vectors=validation.include_tweet_vectors,
                            feature_arm=validation.feature_arm)
    if not len(train) or not len(validation):
        raise ValueError("Return probe requires nonempty training and validation splits")
    model.eval().requires_grad_(False)
    train_features = _features(cfg, train, model, device)
    val_features = _features(cfg, validation, model, device)
    del model
    head, history, predicted = _fit_head(cfg, train, validation, train_features, val_features, device, run["seed"])

    arrays, indices = validation.arrays, validation.indices
    last_close = arrays["last_close"][indices]
    frame = pd.DataFrame({"ticker": np.asarray(validation.manifest["spec"]["tickers"])[arrays["ticker"][indices]],
                          "cutoff_us": arrays["cutoff_us"][indices], "actual_return": _returns(validation),
                          "actual_close": arrays["target"][indices, 3], "predicted_return": predicted,
                          "predicted_close": last_close * (1.0 + predicted)})
    validation_summary = summarize_predictions(frame, include_token_losses=False)
    identity = f"{run['run_id']}-e{payload['epoch']}-{uuid.uuid4().hex[:8]}"
    output = resolve_path(cfg, cfg["training"]["output_dir"]) / "return-probes" / identity
    summary = {
        "source_checkpoint": str(checkpoint), "source_checkpoint_sha256": source_hash,
        "source_run_id": run["run_id"], "source_epoch": payload["epoch"], "arm": run["arm"],
        "dataset_signature": validation.manifest["signature"], "seed": run["seed"], "device": str(device),
        "feature_precision": cfg["training"]["precision"] if device.type == "cuda" else "fp32",
        "feature_width": train_features.shape[1], "head_parameters": sum(value.numel() for value in head.values()),
        "objective": "MAE on next-candle close-to-close return in basis points", "training_samples": len(train),
        "optimizer": {key: cfg["training"][key] for key in ("epochs", "batch_size", "learning_rate", "weight_decay")},
        "best_epoch": min(history, key=lambda row: row["validation_return_mae_bp"])["epoch"],
        "validation": validation_summary, "history": history, "seconds": time.perf_counter() - started,
        "head_checkpoint": str(output / "probe.pt"), "metrics_path": str(output / "metrics.json"),
    }
    output.mkdir(parents=True, exist_ok=False)
    _checkpoint(output / "probe.pt", {"format_version": 1, "head": head, "metadata": summary})
    write_json(output / "metrics.json", summary)
    return summary
