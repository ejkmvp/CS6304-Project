from __future__ import annotations

import logging

import numpy as np
import torch

from .config import resolve_path
from .kronos_backend import choose_device, pretrained_kwargs
from .prepare import ForecastDataset, iter_bin_tweet_vectors, load_bin_features, save_bin_features
from .storage import SQLiteStore, require_manifest

LOG = logging.getLogger(__name__)
FEATURES = ("signed_mean", "signed_std", "signed_min", "signed_max", "non_neutral_mean")


def _load_head(cfg, reference, device):
    from transformers import AutoModelForSequenceClassification

    kwargs = pretrained_kwargs(cfg, reference, cfg["finbert"]["local_files_only"])
    model = AutoModelForSequenceClassification.from_pretrained(reference["id"], **kwargs).eval()
    labels = {label.lower(): int(index) for index, label in model.config.id2label.items()}
    if set(labels) != {"positive", "negative", "neutral"} or model.config.model_type != "bert":
        raise ValueError("Sentiment preparation requires a BERT head with positive, negative, and neutral labels")
    pooler = model.bert.pooler
    head = torch.nn.Sequential(pooler.dense, pooler.activation, model.classifier).eval().requires_grad_(False)
    return head.to(device, dtype=torch.float32), labels


@torch.inference_mode()
def _pool_sentiment(cfg, store, ticker, starts, ends, embedding, head, labels, device):
    bins = len(starts)
    counts = np.zeros(bins, dtype=np.int64)
    total = np.zeros(bins, dtype=np.float64)
    squares = np.zeros_like(total)
    non_neutral = np.zeros_like(total)
    minimum = np.full(bins, np.inf)
    maximum = np.full(bins, -np.inf)
    for positions, vectors in iter_bin_tweet_vectors(cfg, store, ticker, starts, ends, embedding):
        probabilities = head(torch.from_numpy(vectors).to(device)).softmax(dim=-1).cpu().numpy()
        positive = probabilities[:, labels["positive"]].astype(np.float64)
        negative = probabilities[:, labels["negative"]].astype(np.float64)
        signed = positive - negative
        np.add.at(counts, positions, 1)
        np.add.at(total, positions, signed)
        np.add.at(squares, positions, signed ** 2)
        np.add.at(non_neutral, positions, positive + negative)
        np.minimum.at(minimum, positions, signed)
        np.maximum.at(maximum, positions, signed)
    occupied = counts > 0
    mean = total[occupied] / counts[occupied]
    std = np.sqrt(np.maximum(0.0, squares[occupied] / counts[occupied] - mean ** 2))
    features = np.zeros((bins, len(FEATURES)), dtype=np.float64)
    features[occupied] = np.column_stack((mean, std, minimum[occupied], maximum[occupied],
                                          non_neutral[occupied] / counts[occupied]))
    return features, counts


def build_sentiment(cfg, store):
    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    data = ForecastDataset(directory, "train", verify=True)
    source = data.manifest["spec"]
    arrays = data.arrays
    counts = arrays["bin_counts"]
    signature = data.manifest["signature"]
    output = directory / "sentiment"
    if output.exists():
        _, sentiment_signature = load_bin_features(directory, "sentiment", signature, len(counts))
        return {"path": str(output), "signature": sentiment_signature, "features": list(FEATURES)}

    dataset_id = source["dataset_id"]
    embedding = source["embedding"]
    if cfg["data"]["dataset_id"] != dataset_id or require_manifest(store, dataset_id, "embeddings") != embedding:
        raise ValueError("The cached embeddings must match the dataset export")
    reference = embedding["spec"]["reference"]
    device = choose_device(cfg["finbert"]["device"])
    head, labels = _load_head(cfg, reference, device)
    if isinstance(store, SQLiteStore) and cfg["storage"].get("sqlite_warm_cache", False):
        store.warm_file_cache()
    tickers = source["tickers"]
    bins_per_ticker, remainder = divmod(len(counts), len(tickers))
    if remainder:
        raise ValueError("Dataset bin layout does not match its ticker list")
    pooled = np.empty((len(counts), len(FEATURES)), dtype=np.float64)
    for index, ticker in enumerate(tickers):
        bins = slice(index * bins_per_ticker, (index + 1) * bins_per_ticker)
        LOG.info("Computing sentiment features for %s", ticker)
        pooled[bins], observed = _pool_sentiment(cfg, store, ticker, arrays["bin_starts"][bins],
                                                 arrays["bin_ends"][bins], embedding, head, labels, device)
        if not np.array_equal(observed, counts[bins]):
            raise ValueError(f"Sentiment tweet counts do not match the exported bins for {ticker}")

    return save_bin_features(data, "sentiment", pooled, {"features": list(FEATURES),
                             "embedding_version": embedding["version"], "classifier": reference})
