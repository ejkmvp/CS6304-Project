from __future__ import annotations

import json
import logging
import tempfile
from collections import Counter
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import torch

from .config import data_bounds, file_sha256, fingerprint, from_us, resolve_path, utc_us, write_json
from .ingest import tweet_settings
from .kronos_backend import choose_device, load_tokenizer
from .storage import SQLiteStore, encode_json, key, require_manifest, time_key

LOG = logging.getLogger(__name__)
MINUTE_US = 60_000_000


def session_intervals(cfg):
    start, end = data_bounds(cfg)
    timezone = cfg["market"]["timezone"]
    left = from_us(start).tz_convert(timezone).date()
    right = from_us(end).tz_convert(timezone).date()
    calendar = xcals.get_calendar(cfg["market"]["calendar"],
                                  start=str(pd.Timestamp(left) - pd.Timedelta(days=15)), end=str(right))
    schedule = calendar.schedule
    interval = cfg["market"]["interval_minutes"] * MINUTE_US
    regular, off_hours = [], {}
    previous_close = None
    for label, session in schedule.iterrows():
        opn, close = utc_us(session["open"]), utc_us(session["close"])
        day = str(pd.Timestamp(label).date())
        if previous_close is not None and opn >= start and opn < end:
            off_hours[day] = {"start_us": previous_close, "end_us": opn, "kind": 1,
                              "coverage": previous_close >= start}
        for bar_end in range(opn + interval, close + 1, interval):
            if bar_end - interval >= start and bar_end <= end:
                regular.append({"start_us": bar_end - interval, "end_us": bar_end,
                                "session": day, "kind": 0, "coverage": True})
        previous_close = close
    return regular, off_hours


def split_for_target(cfg, start_us, end_us):
    for number, name in enumerate(("train", "validation", "test")):
        bounds = cfg["splits"][name]
        left = utc_us(bounds["start"], cfg["market"]["timezone"])
        right = utc_us(bounds["end"], cfg["market"]["timezone"])
        if left <= start_us and end_us <= right and start_us < right:
            return number
    return None


def normalize_window(history, target, epsilon, clip):
    mean = history.mean(axis=0)
    scale = history.std(axis=0, ddof=0) + epsilon
    x = np.clip((history - mean) / scale, -clip, clip).astype(np.float32)
    y = np.clip((target - mean) / scale, -clip, clip).astype(np.float32)
    return x, y, mean.astype(np.float32), scale.astype(np.float32)


def iter_bin_tweet_refs(cfg, store, ticker, starts, ends, reference_column):
    positions, references = [], []
    prefix = key(cfg["data"]["dataset_id"], ticker, "")
    for row_number, (_, columns) in enumerate(store.scan_prefix("tweet_index", prefix), start=1):
        available = int(columns[b"meta:available_us"])
        position = int(np.searchsorted(ends, available, side="right"))
        if position < len(ends) and available >= starts[position]:
            positions.append(position)
            references.append(columns[reference_column])
        if len(positions) >= 512:
            yield np.asarray(positions, dtype=np.int64), references
            positions, references = [], []
        if row_number % 100_000 == 0:
            LOG.info("Read %s indexed tweets for %s", row_number, ticker)
    if positions:
        yield np.asarray(positions, dtype=np.int64), references


def iter_bin_tweet_texts(cfg, store, ticker, starts, ends):
    for positions, references in iter_bin_tweet_refs(cfg, store, ticker, starts, ends, b"ref:tweet"):
        rows = store.rows("tweets", list(set(references)), columns=[b"text:clean"])
        texts = []
        for reference in references:
            text = rows.get(reference, {}).get(b"text:clean")
            if text is None:
                raise ValueError(f"Missing clean text for {reference.decode()}")
            texts.append(text.decode())
        yield positions, texts


def iter_bin_tweet_vectors(cfg, store, ticker, starts, ends, embedding_manifest):
    width = embedding_manifest["spec"]["width"]
    version = embedding_manifest["version"]
    dtype = np.dtype(embedding_manifest["spec"]["dtype"])
    prefix = key(version, "")
    for positions, content_hashes in iter_bin_tweet_refs(cfg, store, ticker, starts, ends, b"ref:content_hash"):
        keys = [prefix + content_hash for content_hash in content_hashes]
        rows = store.rows("embeddings", list(set(keys)), columns=[b"vector:cls"])
        vectors = np.empty((len(keys), width), dtype=np.float32)
        for index, row in enumerate(keys):
            raw = rows.get(row, {}).get(b"vector:cls")
            if raw is None:
                raise ValueError(f"Missing embedding for {ticker}/{row.decode()}; rerun embed-tweets")
            vector = np.frombuffer(raw, dtype=dtype)
            if vector.shape != (width,):
                raise ValueError("Cached embedding width differs from the embedding manifest")
            vectors[index] = vector
        yield positions, vectors


def pool_ticker(cfg, store, ticker, intervals, embedding_manifest, recent_tweets=None):
    width = embedding_manifest["spec"]["width"]
    version = embedding_manifest["version"]
    sums = np.zeros((len(intervals), width), dtype=np.float64)
    counts = np.zeros(len(intervals), dtype=np.int64)
    starts = np.array([slot["start_us"] for slot in intervals], dtype=np.int64)
    ends = np.array([slot["end_us"] for slot in intervals], dtype=np.int64)
    for positions, vectors in iter_bin_tweet_vectors(cfg, store, ticker, starts, ends, embedding_manifest):
        for position, vector in zip(positions, vectors):
            sums[position] += vector
            if recent_tweets is not None:
                # Rows arrive in availability order. Once full, each bin overwrites its oldest slot.
                recent_tweets[position, counts[position] % recent_tweets.shape[1]] = vector
            counts[position] += 1
    means = np.divide(sums, counts[:, None], out=np.zeros_like(sums), where=counts[:, None] > 0).astype(np.float32)
    for slot, mean, count in zip(intervals, means, counts):
        row = key(cfg["data"]["dataset_id"], version, ticker, time_key(slot["end_us"]), slot["kind"])
        meta = {**slot, "post_count": int(count), "embedding_version": version, "pooling": "uniform_mean",
                "coverage_assumption": cfg["preprocess"]["coverage_assumption"], "dtype": "<f4"}
        store.put("social_bins", row, {b"vector:mean": mean.astype("<f4").tobytes(),
                                        b"meta:json": encode_json(meta)})
    return means, counts


def _save_arrays(output, arrays):
    for name, array in arrays.items():
        np.save(output / f"{name}.npy", array, allow_pickle=False)


def build_dataset(cfg, store, tokenizer_bundle=None):
    dataset = cfg["data"]["dataset_id"]
    tweet_import = require_manifest(store, dataset, "tweets")
    bar_import = require_manifest(store, dataset, "bars")
    embedded = require_manifest(store, dataset, "embeddings")
    if fingerprint(tweet_import["provenance"]["data_settings"]) != fingerprint(tweet_settings(cfg)):
        raise ValueError("Current data settings differ from the tweet import; use a new dataset_id and reimport")
    if fingerprint(bar_import["provenance"]["market"]) != fingerprint(cfg["market"]):
        raise ValueError("Current market settings differ from the bar import; use a new dataset_id and reimport")
    if embedded["tweet_import"] != tweet_import["signature"]:
        raise ValueError("Embedding manifest does not match the tweet import")
    output = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Dataset directory is not empty: {output}. Use a new preprocess.dataset_dir.")
    output.mkdir(parents=True, exist_ok=True)
    tokenizer, refs = tokenizer_bundle or load_tokenizer(cfg)
    tokenizer = tokenizer.eval().requires_grad_(False).to(choose_device(cfg["kronos"]["device"]))
    if tokenizer.s1_bits != tokenizer.s2_bits:
        raise ValueError("Upstream half-token encoding requires equal coarse/fine bit widths")
    lookback = cfg["preprocess"]["lookback_bars"]
    regular, off_hours = session_intervals(cfg)
    intervals = sorted([*regular, *off_hours.values()], key=lambda item: (item["end_us"], item["start_us"]))
    regular_index = {slot["end_us"]: i for i, slot in enumerate(intervals) if slot["kind"] == 0}
    off_index = {slot["end_us"]: i for i, slot in enumerate(intervals) if slot["kind"] == 1}
    tweets_per_bin = cfg["preprocess"].get("tweets_per_bin", 0)
    recent_tweets = None
    if tweets_per_bin:
        shape = (len(cfg["data"]["tickers"]) * len(intervals), tweets_per_bin, embedded["spec"]["width"])
        recent_tweets = np.lib.format.open_memmap(output / "bin_tweet_vectors.npy", mode="w+",
                                                dtype=embedded["spec"]["dtype"], shape=shape)
        recent_tweets.fill(0)
    samples, bin_means, bin_counts, bin_starts, bin_ends, bin_kinds = [], [], [], [], [], []
    quality = {}
    if isinstance(store, SQLiteStore) and cfg["storage"].get("sqlite_warm_cache", False):
        store.warm_file_cache()
    for ticker_number, ticker in enumerate(cfg["data"]["tickers"]):
        LOG.info("Pooling and aligning %s", ticker)
        offset = ticker_number * len(intervals)
        means, counts = pool_ticker(
            cfg, store, ticker, intervals, embedded,
            recent_tweets=recent_tweets[offset:offset + len(intervals)] if recent_tweets is not None else None,
        )
        bin_means.append(means)
        bin_counts.append(counts)
        bin_starts.extend(slot["start_us"] for slot in intervals)
        bin_ends.extend(slot["end_us"] for slot in intervals)
        bin_kinds.extend(slot["kind"] for slot in intervals)
        bars = {}
        for _, columns in store.scan_prefix("bars", key(dataset, ticker, "")):
            bar = json.loads(columns[b"meta:json"])
            bars[bar["end_us"]] = bar
        stats = Counter()
        present = np.array([slot["end_us"] in bars and
                            bars[slot["end_us"]]["start_us"] == slot["start_us"] for slot in regular])
        stats["expected_regular_bars"] = len(regular)
        stats["missing_regular_bars"] = int((~present).sum())
        for position in range(lookback - 1, len(regular) - 1):
            current, target_slot = regular[position], regular[position + 1]
            split = split_for_target(cfg, target_slot["start_us"], target_slot["end_us"])
            if split is None or current["session"] != target_slot["session"]:
                continue
            if not present[position - lookback + 1:position + 2].all():
                stats["windows_rejected_missing_market"] += 1
                continue
            off = off_hours.get(current["session"])
            if cfg["preprocess"]["include_off_hours"] and (off is None or not off["coverage"]):
                stats["windows_rejected_unknown_off_hours"] += 1
                continue
            history_slots = regular[position - lookback + 1:position + 1]
            history = np.array([bars[slot["end_us"]]["values"] for slot in history_slots], dtype=np.float64)
            target = np.array(bars[target_slot["end_us"]]["values"], dtype=np.float64)
            social = [offset + regular_index[slot["end_us"]] for slot in history_slots]
            if cfg["preprocess"]["include_off_hours"]:
                social.append(offset + off_index[off["end_us"]])
            stamps = [from_us(slot["start_us"]).tz_convert(cfg["market"]["timezone"])
                      for slot in history_slots]
            stamp_features = [[s.minute, s.hour, s.weekday(), s.day, s.month] for s in stamps]
            samples.append({"ticker": ticker_number, "cutoff_us": current["end_us"],
                            "target_end_us": target_slot["end_us"], "split": split,
                            "history": history, "target": target, "social_index": social,
                            "stamps": stamp_features})
            stats[("train", "validation", "test")[split]] += 1
        quality[ticker] = dict(stats)
        if any(stats[name] == 0 for name in ("train", "validation", "test")):
            raise ValueError(f"{ticker} has an empty split: {dict(stats)}. Adjust dates/universe or market coverage.")
    if recent_tweets is not None:
        recent_tweets.flush()
        del recent_tweets
    samples.sort(key=lambda sample: (sample["cutoff_us"], sample["ticker"]))
    if not samples:
        raise ValueError("No aligned examples. Inspect market dates, missing bars, and split boundaries")
    split_counts = Counter(sample["split"] for sample in samples)
    if set(split_counts) != {0, 1, 2}:
        raise ValueError(f"All three splits need data; actual counts are {split_counts}")
    token_dtype = np.uint16 if max(tokenizer.s1_bits, tokenizer.s2_bits) <= 16 else np.int64
    n = len(samples)
    arrays = {
        "x_coarse": np.empty((n, lookback), dtype=token_dtype),
        "x_fine": np.empty((n, lookback), dtype=token_dtype),
        "target_coarse": np.empty(n, dtype=token_dtype), "target_fine": np.empty(n, dtype=token_dtype),
        "mean": np.empty((n, 6), dtype=np.float32), "scale": np.empty((n, 6), dtype=np.float32),
        "target": np.array([sample["target"] for sample in samples]),
        "last_close": np.array([sample["history"][-1, 3] for sample in samples]),
        "stamps": np.array([sample["stamps"] for sample in samples], dtype=np.int16),
        "ticker": np.array([sample["ticker"] for sample in samples], dtype=np.int16),
        "cutoff_us": np.array([sample["cutoff_us"] for sample in samples], dtype=np.int64),
        "target_end_us": np.array([sample["target_end_us"] for sample in samples], dtype=np.int64),
        "split": np.array([sample["split"] for sample in samples], dtype=np.int8),
        "social_index": np.array([sample["social_index"] for sample in samples], dtype=np.int64),
        "bin_means": np.concatenate(bin_means), "bin_counts": np.concatenate(bin_counts),
        "bin_starts": np.array(bin_starts, dtype=np.int64), "bin_ends": np.array(bin_ends, dtype=np.int64),
        "bin_kinds": np.array(bin_kinds, dtype=np.int8),
    }
    batch_size = cfg["preprocess"]["token_batch_size"]
    device = next(tokenizer.parameters()).device
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            group = samples[start:start + batch_size]
            normalized, targets, means, scales = zip(*(normalize_window(
                sample["history"], sample["target"], cfg["kronos"]["normalization_epsilon"], cfg["kronos"]["clip"])
                for sample in group))
            past = torch.from_numpy(np.stack(normalized)).to(device)
            future = torch.from_numpy(np.stack(targets)).to(device)
            history_tokens = tokenizer.encode(past, half=True)
            # Labels may see the target; historical INPUT tokens never do.
            label_tokens = tokenizer.encode(torch.cat([past, future[:, None, :]], dim=1), half=True)
            stop = start + len(group)
            for channel, name in enumerate(("coarse", "fine")):
                arrays[f"x_{name}"][start:stop] = history_tokens[channel].cpu().numpy()
                arrays[f"target_{name}"][start:stop] = label_tokens[channel][:, -1].cpu().numpy()
            arrays["mean"][start:stop] = means
            arrays["scale"][start:stop] = scales
            if start % (batch_size * 100) == 0:
                LOG.info("Tokenized %s/%s windows", stop, n)
    _save_arrays(output, arrays)
    preprocessing = {k: v for k, v in cfg["preprocess"].items() if k not in {"dataset_dir", "tweets_per_bin"}}
    if tweets_per_bin:
        preprocessing.update({"tweets_per_bin": tweets_per_bin, "tweet_selection": "most_recent_available"})
    spec = {"dataset_id": dataset, "tweet_import": tweet_import["signature"],
            "bar_import": bar_import["signature"], "embedding": embedded,
            "kronos": refs, "preprocessing": preprocessing,
            "splits": cfg["splits"],
            "tickers": cfg["data"]["tickers"], "market": cfg["market"],
            "normalization": {"epsilon": cfg["kronos"]["normalization_epsilon"], "clip": cfg["kronos"]["clip"]}}
    manifest = {"format_version": 1, "signature": fingerprint(spec), "spec": spec,
                "n_samples": n, "text_width": embedded["spec"]["width"],
                "split_counts": {name: split_counts[i] for i, name in enumerate(("train", "validation", "test"))},
                "quality_by_ticker": quality,
                "files": {path.name: file_sha256(path) for path in sorted(output.glob("*.npy"))}}
    write_json(output / "manifest.json", manifest)
    store.put_json("manifests", key(dataset, "dataset", manifest["signature"]), manifest)
    store.flush()
    return {"path": str(output), "signature": manifest["signature"], "samples": n,
            "split_counts": manifest["split_counts"], "quality_by_ticker": quality}


def load_bin_features(directory, feature_arm, dataset_signature, bins):
    directory = directory / feature_arm
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Run prepare-{feature_arm} for this dataset to build its bin features")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = manifest["spec"]
    if spec["dataset_signature"] != dataset_signature or fingerprint(spec) != manifest["signature"]:
        raise ValueError(f"{feature_arm} feature manifest does not match the dataset")
    path = directory / f"bin_{feature_arm}.npy"
    if file_sha256(path) != spec["array_sha256"]:
        raise ValueError(f"{feature_arm} feature checksum mismatch")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (bins, len(spec["features"])) or values.dtype != np.float32:
        raise ValueError(f"{feature_arm} feature array does not match the manifest")
    return values, manifest["signature"]


def save_bin_features(data, feature_arm, pooled, details):
    counts = data.arrays["bin_counts"]
    training_bins = np.unique(data.arrays["social_index"][data.indices])
    training_bins = training_bins[counts[training_bins] > 0]
    if not len(training_bins) or not np.isfinite(pooled).all():
        raise ValueError(f"{feature_arm} features need finite values and populated training bins")
    mean = pooled[training_bins].mean(axis=0)
    scale = pooled[training_bins].std(axis=0)
    scale[scale < 1e-6] = 1.0
    occupied = counts > 0
    pooled[occupied] = (pooled[occupied] - mean) / scale
    output = data.directory / feature_arm
    with tempfile.TemporaryDirectory(dir=data.directory, prefix=f".{feature_arm}-") as staging_dir:
        staging = Path(staging_dir)
        path = staging / f"bin_{feature_arm}.npy"
        np.save(path, pooled.astype(np.float32), allow_pickle=False)
        spec = {**details, "dataset_signature": data.manifest["signature"], "mean": mean.tolist(),
                "scale": scale.tolist(), "training_bins": len(training_bins), "array_sha256": file_sha256(path)}
        signature = fingerprint(spec)
        write_json(staging / "manifest.json", {"spec": spec, "signature": signature})
        staging.rename(output)
    return {"path": str(output), "signature": signature, "features": details["features"]}


class ForecastDataset(torch.utils.data.Dataset):
    def __init__(self, directory, split, verify=False, *, include_tweet_vectors=False, include_sentiment=False,
                 feature_arm=None):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("format_version") != 1:
            raise ValueError("Unsupported dataset format version")
        if fingerprint(self.manifest["spec"]) != self.manifest["signature"]:
            raise ValueError("Dataset manifest signature does not match its specification")
        self.split_name = split
        self.include_tweet_vectors = include_tweet_vectors
        self.feature_arm = feature_arm or ("sentiment" if include_sentiment else None)
        self.pooled_text_sources = None
        if verify:
            for name, expected in self.manifest["files"].items():
                if file_sha256(self.directory / name) != expected:
                    raise ValueError(f"Dataset checksum mismatch: {name}")
        self._open()

    def _open(self):
        self.arrays = {Path(name).stem: np.load(self.directory / name, mmap_mode="r", allow_pickle=False)
                       for name in self.manifest["files"]}
        if self.include_tweet_vectors and "bin_tweet_vectors" not in self.arrays:
            raise ValueError("This arm needs individual tweet vectors. Build a dataset with preprocess.tweets_per_bin=8.")
        if self.feature_arm:
            self.arrays[f"bin_{self.feature_arm}"], self.feature_signature = load_bin_features(
                self.directory, self.feature_arm, self.manifest["signature"], len(self.arrays["bin_counts"]),
            )
        code = {"train": 0, "validation": 1, "test": 2}[self.split_name]
        self.indices = np.flatnonzero(self.arrays["split"] == code)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("arrays", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        actual = int(self.indices[index])
        names = ("x_coarse", "x_fine", "target_coarse", "target_fine", "mean", "scale", "target", "last_close",
                 "stamps", "ticker", "cutoff_us", "target_end_us")
        result = {name: torch.from_numpy(np.array(self.arrays[name][actual], copy=True)) for name in names}
        slots = self.arrays["social_index"][actual]
        age = (int(self.arrays["cutoff_us"][actual]) - self.arrays["bin_ends"][slots]) / MINUTE_US
        duration = (self.arrays["bin_ends"][slots] - self.arrays["bin_starts"][slots]) / MINUTE_US
        if (age < 0).any() or (duration <= 0).any():
            raise ValueError("Social slot extends beyond the forecast cutoff or has invalid duration")
        counts = self.arrays["bin_counts"][slots]
        result.update({
            "social_counts": torch.from_numpy(counts),
            "social_kind": torch.from_numpy(np.array(self.arrays["bin_kinds"][slots], copy=True)),
            "social_time": torch.from_numpy(np.stack([np.log1p(age / 15), np.log1p(duration / 15)], axis=-1)
                                             .astype(np.float32)),
            "sample_index": torch.tensor(actual, dtype=torch.int64),
        })
        if self.include_tweet_vectors:
            vectors = self.arrays["bin_tweet_vectors"][slots]
            result["tweet_vectors"] = torch.from_numpy(vectors)
            result["tweet_mask"] = torch.from_numpy(np.arange(vectors.shape[1]) < counts[:, None])
        else:
            text_slots = slots if self.pooled_text_sources is None else self.pooled_text_sources[slots]
            text_array = f"bin_{self.feature_arm}" if self.feature_arm else "bin_means"
            result[self.feature_arm or "social"] = torch.from_numpy(self.arrays[text_array][text_slots])
        return result
