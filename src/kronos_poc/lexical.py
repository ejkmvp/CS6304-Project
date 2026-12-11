from __future__ import annotations

import json
import logging
import re
import tempfile
from pathlib import Path

import numpy as np

from .config import file_sha256, fingerprint, resolve_path, write_json
from .prepare import ForecastDataset, iter_bin_tweet_texts
from .storage import SQLiteStore, require_manifest

LOG = logging.getLogger(__name__)
FEATURES = 32_768
METADATA = re.compile(r"\$\w+|@user\b|\burl\b", re.IGNORECASE)
WORD = r"(?u)\b[^\W\d_]{2,}\b"


def _words(text):
    return METADATA.sub(" ", text.lower())


def load_lexical(data):
    from scipy.sparse import load_npz

    directory = data.directory / "lexical"
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise ValueError("Run prepare-lexical for this dataset")
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    spec = saved["spec"]
    path = directory / "bin_lexical.npz"
    if (spec["dataset_signature"] != data.manifest["signature"] or fingerprint(spec) != saved["signature"]
            or file_sha256(path) != spec["array_sha256"]):
        raise ValueError("The lexical feature manifest or checksum does not match the dataset")
    matrix = load_npz(path)
    if matrix.shape != (len(data.arrays["bin_counts"]), spec["hash_dimensions"]) or matrix.format != "csr":
        raise ValueError("The lexical feature matrix does not match its manifest")
    return matrix, saved["signature"]


def build_lexical(cfg, store):
    from scipy.sparse import coo_matrix, csr_matrix, save_npz, vstack
    from sklearn.feature_extraction.text import HashingVectorizer

    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    data = ForecastDataset(directory, "train", verify=True)
    counts = data.arrays["bin_counts"]
    output = directory / "lexical"
    if output.exists():
        matrix, signature = load_lexical(data)
        return {"path": str(output), "signature": signature, "features": matrix.shape[1]}
    source = data.manifest["spec"]
    dataset = source["dataset_id"]
    imported = require_manifest(store, dataset, "tweets")
    if cfg["data"]["dataset_id"] != dataset or imported["signature"] != source["tweet_import"]:
        raise ValueError("The stored tweets must match the dataset export")
    if isinstance(store, SQLiteStore) and cfg["storage"].get("sqlite_warm_cache", False):
        store.warm_file_cache()

    vectorizer = HashingVectorizer(n_features=FEATURES, ngram_range=(1, 2), binary=True, norm=None,
                                   alternate_sign=False, dtype=np.float32, token_pattern=WORD, preprocessor=_words)
    tickers = source["tickers"]
    width, remainder = divmod(len(counts), len(tickers))
    if remainder:
        raise ValueError("Dataset bin layout does not match its ticker list")
    matrices = []
    for index, ticker in enumerate(tickers):
        bins = slice(index * width, (index + 1) * width)
        observed = np.zeros(width, dtype=np.int64)
        pieces = []
        LOG.info("Building sparse word features for %s", ticker)
        for positions, texts in iter_bin_tweet_texts(cfg, store, ticker, data.arrays["bin_starts"][bins],
                                                      data.arrays["bin_ends"][bins]):
            unique, inverse = np.unique(positions, return_inverse=True)
            weights = csr_matrix((np.ones(len(positions), dtype=np.float32), (inverse, np.arange(len(positions)))),
                                 shape=(len(unique), len(positions)))
            summed = (weights @ vectorizer.transform(texts)).tocoo()
            pieces.append((unique[summed.row], summed.col, summed.data))
            np.add.at(observed, positions, 1)
        if not np.array_equal(observed, counts[bins]):
            raise ValueError(f"Lexical tweet counts do not match the exported bins for {ticker}")
        if pieces:
            rows, cols, values = (np.concatenate(parts) for parts in zip(*pieces))
            matrix = coo_matrix((values, (rows, cols)), shape=(width, FEATURES)).tocsr()
            matrix = matrix.multiply((1.0 / np.maximum(observed, 1)).astype(np.float32)[:, None]).tocsr()
        else:
            matrix = csr_matrix((width, FEATURES), dtype=np.float32)
        matrices.append(matrix)

    with tempfile.TemporaryDirectory(dir=directory, prefix=".lexical-") as temporary:
        staging = Path(temporary)
        path = staging / "bin_lexical.npz"
        save_npz(path, vstack(matrices, format="csr"))
        spec = {
            "dataset_signature": data.manifest["signature"], "tweet_import": source["tweet_import"],
            "hash_dimensions": FEATURES, "ngram_range": [1, 2], "token_pattern": WORD,
            "metadata_pattern": METADATA.pattern, "aggregation": "fraction_of_bin_tweets_containing_each_hash",
            "array_sha256": file_sha256(path),
        }
        signature = fingerprint(spec)
        write_json(staging / "manifest.json", {"spec": spec, "signature": signature})
        staging.rename(output)
    return {"path": str(output), "signature": signature, "features": FEATURES}


def pool_words(values, slots, counts, recent):
    from scipy.sparse import csr_matrix
    from sklearn.preprocessing import normalize

    rows, columns = np.nonzero(recent & (counts > 0))
    per_window = (counts * recent).sum(axis=1)
    weights = (counts[rows, columns] / per_window[rows]).astype(np.float32)
    assign = csr_matrix((weights, (rows, slots[rows, columns])), shape=(len(slots), values.shape[0]))
    return normalize(assign @ values, copy=False)
