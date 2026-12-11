from __future__ import annotations

import copy
import importlib.metadata
import json
import logging
import math
import platform
import random
import time
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from .config import CAPPED_TWEET_ARMS, TEXT_FEATURE_ARMS, canonical_json, fingerprint, public_config, resolve_path, write_json
from .kronos_backend import AdaptedKronos, choose_device, load_backbone, load_pinned_tokenizer
from .metrics import summarize_predictions
from .prepare import ForecastDataset
from .storage import key

LOG = logging.getLogger(__name__)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _autocast(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16; use training.precision=fp16 or fp32")
    return torch.autocast("cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)


def _to_device(batch, device):
    return {name: value.to(device, non_blocking=device.type == "cuda") for name, value in batch.items()}


def _check_dataset_config(cfg, manifest):
    spec = manifest["spec"]
    if canonical_json(cfg["splits"]) != canonical_json(spec["splits"]):
        raise ValueError("Configured split dates differ from the dataset. Rebuild into a new dataset_dir.")
    if cfg["data"]["tickers"] != spec["tickers"]:
        raise ValueError("Configured ticker universe differs from the dataset")
    if cfg["preprocess"]["lookback_bars"] != spec["preprocessing"]["lookback_bars"]:
        raise ValueError("Configured lookback differs from the dataset")


def _evaluation_indices(dataset, cfg):
    cap = cfg["evaluation"]["max_samples"]
    if cap is None or cap >= len(dataset):
        return dataset
    if cap < 1:
        raise ValueError("evaluation.max_samples must be positive or null")
    # Choose entire forecast cutoffs to preserve cross-stock RankIC where possible.
    cutoffs = dataset.arrays["cutoff_us"][dataset.indices]
    unique = np.unique(cutoffs)
    rng = np.random.default_rng(cfg["evaluation"]["seed"])
    selected, count = [], 0
    for cutoff in rng.permutation(unique):
        positions = np.flatnonzero(cutoffs == cutoff)
        if count + len(positions) > cap and selected:
            continue
        selected.extend(positions.tolist())
        count += len(positions)
        if count >= cap:
            break
    return Subset(dataset, sorted(selected))


@torch.inference_mode()
def evaluate_model(model, tokenizer, dataset, cfg, device):
    evaluation = cfg["evaluation"]
    selection = _evaluation_indices(dataset, cfg)
    if not len(selection):
        raise ValueError("Evaluation split is empty")
    loader = DataLoader(selection, batch_size=evaluation["batch_size"], shuffle=False,
                        num_workers=cfg["training"]["num_workers"], pin_memory=device.type == "cuda")
    model.eval()
    tokenizer.eval()
    generator = torch.Generator(device=device).manual_seed(evaluation["seed"])
    # A separate stream makes sampled token-loss conditioning independent of forecast sample count.
    loss_generator = torch.Generator(device=device).manual_seed(evaluation["seed"] + 1)
    tickers = dataset.manifest["spec"]["tickers"]
    evaluation_signature = fingerprint({
        **{k: evaluation[k] for k in ("seed", "sample_count", "temperature", "top_p", "top_k",
                                      "batch_size", "max_samples")},
        "device_type": device.type,
        "precision": cfg["training"]["precision"] if device.type == "cuda" else "fp32",
    })
    records, start = [], time.perf_counter()
    for batch in loader:
        batch = _to_device(batch, device)
        with _autocast(device, cfg["training"]["precision"]):
            losses = model.token_losses(batch, generator=loss_generator)
            predicted = model.forecast(batch, tokenizer, evaluation, generator=generator)
        predicted = predicted.double().cpu().numpy()
        target = batch["target"].cpu().numpy()
        last = batch["last_close"].cpu().numpy()
        if not np.isfinite(predicted).all() or not all(torch.isfinite(value).all() for value in losses.values()):
            raise FloatingPointError("Non-finite forecast or token loss")
        for i in range(len(last)):
            row = {"ticker": tickers[int(batch["ticker"][i])],
                   "cutoff_us": int(batch["cutoff_us"][i]), "target_end_us": int(batch["target_end_us"][i]),
                   "last_close": float(last[i]), "actual_close": float(target[i, 3]),
                   "predicted_close": float(predicted[i, 3]),
                   "actual_return": float(target[i, 3] / last[i] - 1),
                   "predicted_return": float(predicted[i, 3] / last[i] - 1),
                   "dataset_signature": dataset.manifest["signature"], "evaluation_signature": evaluation_signature}
            row.update({name: float(value[i].cpu()) for name, value in losses.items()})
            row.update({f"predicted_{name}": float(predicted[i, j]) for j, name in
                        enumerate(("open", "high", "low", "close", "volume", "amount"))})
            row["invalid_predicted_candle"] = bool(predicted[i, 2] > min(predicted[i, 0], predicted[i, 3])
                                                   or predicted[i, 1] < max(predicted[i, 0], predicted[i, 3])
                                                   or (predicted[i, :4] <= 0).any()
                                                   or (predicted[i, 4:] < 0).any())
            records.append(row)
    frame = pd.DataFrame(records)
    summary = summarize_predictions(frame)
    summary.update({"seconds": time.perf_counter() - start, "split": dataset.split_name,
                    "dataset_signature": dataset.manifest["signature"],
                    "evaluation_signature": evaluation_signature,
                    "invalid_predicted_candle_fraction": float(frame.invalid_predicted_candle.mean()),
                    "settings": copy.deepcopy(evaluation)})
    return summary, frame


def _optimizer(model, cfg):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        target = no_decay if parameter.ndim < 2 or "norm" in name or name.endswith("bias") else decay
        target.append(parameter)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg["training"]["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0}],
                             lr=cfg["training"]["learning_rate"], betas=(0.9, 0.999))


def _checkpoint(path, payload):
    temporary = Path(str(path) + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_experiments(cfg, store=None, backbone_factory=None, tokenizer=None):
    tc = cfg["training"]
    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    train = ForecastDataset(directory, "train", verify=True)
    validation = ForecastDataset(directory, "validation")
    _check_dataset_config(cfg, train.manifest)
    if any(arm in CAPPED_TWEET_ARMS for arm in tc["arms"]):
        tweet_train = ForecastDataset(directory, "train", include_tweet_vectors=True)
        tweet_validation = ForecastDataset(directory, "validation", include_tweet_vectors=True)
    feature_data = {
        arm: (ForecastDataset(directory, "train", feature_arm=arm),
              ForecastDataset(directory, "validation", feature_arm=arm))
        for arm in tc["arms"] if arm in TEXT_FEATURE_ARMS
    }
    device = choose_device(tc["device"])
    tokenizer = tokenizer or load_pinned_tokenizer(cfg, train.manifest["spec"]["kronos"])
    tokenizer = tokenizer.to(device).eval().requires_grad_(False)
    ticker_codes = train.arrays["ticker"][train.indices]
    groups, group_counts = np.unique(ticker_codes, return_counts=True)
    if len(groups) != len(cfg["data"]["tickers"]):
        raise ValueError("Every selected ticker needs training samples; revise universe or date coverage")
    counts = dict(zip(groups.tolist(), group_counts.tolist()))
    weights = torch.tensor([1.0 / counts[int(ticker)] for ticker in ticker_codes], dtype=torch.double)
    epoch_size = len(train) if tc["max_train_samples"] is None else min(len(train), tc["max_train_samples"])
    if epoch_size < 1:
        raise ValueError("No training samples requested")
    results = []
    for seed in tc["seeds"]:
        for arm in tc["arms"]:
            arm_train, arm_validation = train, validation
            if arm in CAPPED_TWEET_ARMS:
                arm_train, arm_validation = tweet_train, tweet_validation
            elif arm in feature_data:
                arm_train, arm_validation = feature_data[arm]
            seed_all(seed)
            backbone = (backbone_factory() if backbone_factory else
                        load_backbone(cfg, train.manifest["spec"]["kronos"]))
            model = AdaptedKronos(backbone, cfg, arm, train.manifest["text_width"]).to(device)
            optimizer = _optimizer(model, cfg)
            batches = math.ceil(epoch_size / tc["batch_size"])
            updates_per_epoch = math.ceil(batches / tc["accumulation_steps"])
            total_updates = updates_per_epoch * tc["epochs"]
            warmup = int(total_updates * tc["warmup_fraction"])

            def lr_factor(step):
                if warmup and step < warmup:
                    return (step + 1) / warmup
                return max(0.0, (total_updates - step) / max(1, total_updates - warmup))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and tc["precision"] == "fp16")
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{arm}-s{seed}-{uuid.uuid4().hex[:6]}"
            output = resolve_path(cfg, tc["output_dir"]) / run_id
            output.mkdir(parents=True, exist_ok=False)
            metadata = {"run_id": run_id, "arm": arm, "seed": seed,
                        "dataset_signature": train.manifest["signature"],
                        "initialization": "test_factory" if backbone_factory else "pretrained",
                        "config": json.loads(canonical_json(public_config(cfg))),
                        "dataset_manifest": train.manifest, "python": platform.python_version(),
                        "torch": str(torch.__version__), "transformers": importlib.metadata.version("transformers"),
                        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "total_parameters": sum(p.numel() for p in model.parameters()), "status": "training"}
            if arm in TEXT_FEATURE_ARMS:
                metadata[f"{arm}_signature"] = arm_train.feature_signature
            write_json(output / "run.json", metadata)
            best, stale, history, training_start = float("inf"), 0, [], time.perf_counter()
            seed_all(seed)  # New fusion parameters must not change the initial training RNG state.
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for epoch in range(tc["epochs"]):
                sampler = WeightedRandomSampler(weights, num_samples=epoch_size, replacement=True,
                                                generator=torch.Generator().manual_seed(seed + epoch))
                loader = DataLoader(arm_train, batch_size=tc["batch_size"], sampler=sampler,
                                    num_workers=tc["num_workers"], pin_memory=device.type == "cuda",
                                    generator=torch.Generator().manual_seed(seed + epoch + 100000))
                model.train()
                optimizer.zero_grad(set_to_none=True)
                train_loss, seen = 0.0, 0
                for step, batch in enumerate(loader):
                    batch = _to_device(batch, device)
                    group_start = (step // tc["accumulation_steps"]) * tc["accumulation_steps"]
                    group_examples = min(tc["accumulation_steps"] * tc["batch_size"],
                                         epoch_size - group_start * tc["batch_size"])
                    with _autocast(device, tc["precision"]):
                        losses = model.token_losses(batch)
                        loss = losses["token_ce"].sum() / group_examples
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite training loss in {run_id}, epoch {epoch + 1}")
                    scaler.scale(loss).backward()
                    train_loss += float(losses["token_ce"].detach().sum().cpu())
                    seen += len(batch["ticker"])
                    if (step + 1) % tc["accumulation_steps"] == 0 or step + 1 == len(loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                       tc["gradient_clip"])
                        before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= before:
                            scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                validation_summary, _ = evaluate_model(model, tokenizer, arm_validation, cfg, device)
                score = validation_summary["macro"][tc["selection_metric"]]
                record = {"epoch": epoch + 1, "training_token_ce": train_loss / seen,
                          "validation": validation_summary, "learning_rate": optimizer.param_groups[0]["lr"]}
                history.append(record)
                improved = score < best
                if improved:
                    best, stale = score, 0
                else:
                    stale += 1
                payload = {"format_version": 1, "run": metadata, "epoch": epoch + 1,
                           "adapter": model.adapter_state(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                           "best_score": best, "selection_metric": tc["selection_metric"],
                           "validation": validation_summary}
                _checkpoint(output / "last.pt", payload)
                if improved:
                    _checkpoint(output / "best.pt", payload)
                write_json(output / "history.json", history)
                LOG.info("%s epoch %d: train CE %.5f, validation %s %.6f", run_id, epoch + 1,
                         train_loss / seen, tc["selection_metric"], score)
                if stale >= tc["patience"]:
                    break
            metadata.update({"status": "complete", "best_validation_score": best, "epochs_run": len(history),
                             "training_seconds": time.perf_counter() - training_start,
                             "peak_cuda_bytes": torch.cuda.max_memory_allocated(device)
                             if device.type == "cuda" else None})
            write_json(output / "run.json", metadata)
            if store is not None:
                store.put_json("runs", key(run_id), metadata)
                store.flush()
            results.append({"run_id": run_id, "directory": str(output), "best_score": best})
            del model, backbone, optimizer, scheduler, scaler
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def _restore_checkpoint(cfg, payload, split, backbone_factory=None):
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    run = payload["run"]
    # Architecture comes from the checkpoint. Evaluation/date/data settings remain explicit.
    cfg = copy.deepcopy(cfg)
    for name in ("lora_rank", "lora_alpha", "lora_dropout", "fusion_heads", "fusion_dropout"):
        cfg["training"][name] = run["config"]["training"][name]
    cfg["training"]["fusion_hidden_width"] = run["config"]["training"].get("fusion_hidden_width")
    cfg["training"]["fusion_context_gate"] = run["config"]["training"].get("fusion_context_gate", False)
    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    arm = run["arm"]
    dataset = ForecastDataset(directory, split, verify=True, include_tweet_vectors=arm in CAPPED_TWEET_ARMS,
                              feature_arm=arm if arm in TEXT_FEATURE_ARMS else None)
    _check_dataset_config(cfg, dataset.manifest)
    if run["dataset_signature"] != dataset.manifest["signature"]:
        raise ValueError("Checkpoint was trained on a different dataset manifest")
    if arm in TEXT_FEATURE_ARMS and run[f"{arm}_signature"] != dataset.feature_signature:
        raise ValueError(f"Checkpoint was trained with different {arm} features")
    device = choose_device(cfg["training"]["device"])
    seed_all(run["seed"])
    backbone = backbone_factory() if backbone_factory else load_backbone(cfg, dataset.manifest["spec"]["kronos"])
    model = AdaptedKronos(backbone, cfg, run["arm"], dataset.manifest["text_width"]).to(device)
    model.load_adapter(payload["adapter"])
    return model, dataset, device


def evaluate_checkpoint(cfg, checkpoint, split="test", store=None, backbone_factory=None, tokenizer=None):
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, dataset, device = _restore_checkpoint(cfg, payload, split, backbone_factory)
    run = payload["run"]
    tokenizer = tokenizer or load_pinned_tokenizer(cfg, dataset.manifest["spec"]["kronos"])
    tokenizer = tokenizer.to(device).eval().requires_grad_(False)
    summary, frame = evaluate_model(model, tokenizer, dataset, cfg, device)
    summary.update({"run_id": run["run_id"], "arm": run["arm"], "checkpoint_epoch": payload["epoch"],
                    "initialization": run["initialization"]})
    if dataset.feature_arm:
        summary[f"{dataset.feature_arm}_signature"] = dataset.feature_signature
    frame["arm"] = run["arm"]
    frame["training_seed"] = run["seed"]
    frame["initialization"] = run["initialization"]
    tag = f"{split}-{summary['evaluation_signature'][:12]}"
    frame.to_csv(checkpoint.parent / f"predictions-{tag}.csv", index=False)
    write_json(checkpoint.parent / f"metrics-{tag}.json", summary)
    if store is not None:
        store.put_json("runs", key(run["run_id"]), summary, column=key("metrics", tag).replace(b"|", b":", 1))
        store.flush()
    return summary
