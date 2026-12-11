from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

CAPPED_TWEET_ARMS = ("tweets_uniform", "tweets_learned")
TEXT_FEATURE_ARMS = ("sentiment", "tfidf")
EXPERIMENT_ARMS = ("market", "presence", "activity", *TEXT_FEATURE_ARMS, "tweets", *CAPPED_TWEET_ARMS)


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)


def fingerprint(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_us(value, naive_tz="UTC") -> int:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize(naive_tz, ambiguous="raise", nonexistent="raise")
    return int(stamp.tz_convert("UTC").value // 1000)


def from_us(value: int) -> pd.Timestamp:
    return pd.Timestamp(int(value), unit="us", tz="UTC")


def data_bounds(cfg) -> tuple[int, int]:
    return tuple(utc_us(cfg["data"][key], cfg["market"]["timezone"]) for key in ("start", "end"))


def load_config(path: str | Path, overrides=()) -> dict:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    for expression in overrides:
        key, separator, raw_value = expression.partition("=")
        if not separator:
            raise ValueError(f"Expected dotted.key=value, got {expression!r}")
        target = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"Unknown configuration key: {key}")
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f"Unknown configuration key: {key}")
        target[parts[-1]] = yaml.safe_load(raw_value)
    root = (path.parent / cfg.pop("project_root", "..")).resolve()
    cfg["_root"] = str(root)
    cfg["_config_path"] = str(path)
    validate_config(cfg)
    return cfg


def resolve_path(cfg, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(cfg["_root"]) / path


def public_config(cfg) -> dict:
    return {key: copy.deepcopy(value) for key, value in cfg.items() if not key.startswith("_")}


def validate_config(cfg):
    if cfg["storage"]["backend"] not in {"hbase", "sqlite"}:
        raise ValueError("storage.backend must be hbase or sqlite")
    storage = cfg["storage"]
    if not isinstance(storage.get("sqlite_warm_cache", False), bool):
        raise ValueError("storage.sqlite_warm_cache must be true or false")
    if not isinstance(storage.get("max_retries", 3), int) or storage.get("max_retries", 3) < 0:
        raise ValueError("storage.max_retries must be a nonnegative integer")
    for name in ("reconnect_idle_seconds", "retry_backoff_seconds"):
        if storage.get(name, 0) < 0:
            raise ValueError(f"storage.{name} must be nonnegative")
    for value in [cfg["data"]["dataset_id"], *cfg["data"]["tickers"]]:
        if not value or "|" in value:
            raise ValueError("Dataset IDs and tickers must be nonempty and cannot contain '|'")
    if len(cfg["data"]["tickers"]) != len(set(cfg["data"]["tickers"])):
        raise ValueError("Duplicate canonical tickers")
    if any(t in cfg["data"]["ticker_aliases"] for t in cfg["data"]["tickers"]):
        raise ValueError("Canonical tickers cannot also be aliases")
    start, end = data_bounds(cfg)
    if start >= end:
        raise ValueError("data.start must precede data.end")
    previous_end = None
    for name in ("train", "validation", "test"):
        split = cfg["splits"][name]
        left = utc_us(split["start"], cfg["market"]["timezone"])
        right = utc_us(split["end"], cfg["market"]["timezone"])
        if not start <= left < right <= end:
            raise ValueError(f"{name} split must fit inside data.start/end")
        if previous_end is not None and left < previous_end:
            raise ValueError("Splits must be chronological and non-overlapping")
        previous_end = right
    if cfg["market"]["interval_minutes"] != 15:
        raise ValueError("This POC implements 15-minute candles; calendar alignment depends on that interval")
    if cfg["market"]["missing_history_policy"] != "reject":
        raise ValueError("Only missing_history_policy=reject is implemented; market bars are never fabricated")
    if cfg["data"]["publication_lag_seconds"] < 0:
        raise ValueError("publication_lag_seconds cannot be negative")
    if cfg["preprocess"]["lookback_bars"] < 1:
        raise ValueError("lookback_bars must be positive")
    tweets_per_bin = cfg["preprocess"].get("tweets_per_bin", 0)
    if not isinstance(tweets_per_bin, int) or isinstance(tweets_per_bin, bool) or tweets_per_bin < 0:
        raise ValueError("preprocess.tweets_per_bin must be a nonnegative integer")
    if cfg["training"]["selection_metric"] not in {"token_ce", "return_mae"}:
        raise ValueError("selection_metric must be token_ce or return_mae")
    if cfg["training"]["precision"] not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16, or bf16")
    fusion_width = cfg["training"].get("fusion_hidden_width")
    if fusion_width is not None and (type(fusion_width) is not int or fusion_width <= 0):
        raise ValueError("training.fusion_hidden_width must be null or a positive integer")
    if not isinstance(cfg["training"].get("fusion_context_gate", False), bool):
        raise ValueError("training.fusion_context_gate must be true or false")
    if cfg["finbert"]["precision"] not in {"fp32", "fp16", "bf16"}:
        raise ValueError("finbert.precision must be fp32, fp16, or bf16")
    for section, names in {
        "training": ["batch_size", "accumulation_steps", "epochs", "patience", "lora_rank", "fusion_heads"],
        "evaluation": ["batch_size", "sample_count", "temperature"],
        "finbert": ["batch_size", "max_length"],
        "storage": ["batch_size"],
    }.items():
        for name in names:
            if cfg[section][name] <= 0:
                raise ValueError(f"{section}.{name} must be positive")
    if cfg["finbert"]["max_length"] > 512:
        raise ValueError("FinBERT supports at most 512 token positions")
    if not 0 < cfg["evaluation"]["top_p"] <= 1:
        raise ValueError("evaluation.top_p must be in (0,1]")
    if not cfg["training"]["arms"] or not set(cfg["training"]["arms"]) <= set(EXPERIMENT_ARMS):
        raise ValueError(f"training.arms must contain one or more of: {', '.join(EXPERIMENT_ARMS)}")
    if len(cfg["training"]["arms"]) != len(set(cfg["training"]["arms"])):
        raise ValueError("Duplicate experiment arms")
    if not cfg["training"]["seeds"] or len(cfg["training"]["seeds"]) != len(set(cfg["training"]["seeds"])):
        raise ValueError("training.seeds must be a nonempty list of distinct seeds")


def write_json(path: str | Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
