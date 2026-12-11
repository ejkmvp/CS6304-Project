from __future__ import annotations

import json
import logging

import numpy as np

from .config import resolve_path, utc_us
from .prepare import ForecastDataset, iter_bin_tweet_texts, load_bin_features, save_bin_features
from .storage import SQLiteStore, key, require_manifest

LOG = logging.getLogger(__name__)
FIT_TWEETS = 100_000
FIT_SEED = 42
COMPONENTS = 128
MAX_TERMS = 25_000
TOKEN_PATTERN = r"(?u)\$?\b\w\w+\b"


def _sample_training_tweets(store, dataset, start, end):
    rng = np.random.default_rng(FIT_SEED)
    sample = []
    seen = 0
    columns = [b"meta:json", b"text:clean"]
    for number, (_, tweet) in enumerate(store.scan_prefix("tweets", key(dataset, ""), columns=columns), start=1):
        available = json.loads(tweet[b"meta:json"])["available_us"]
        if start <= available < end:
            seen += 1
            if len(sample) < FIT_TWEETS:
                sample.append(tweet[b"text:clean"].decode())
            else:
                index = int(rng.integers(seen))
                if index < FIT_TWEETS:
                    sample[index] = tweet[b"text:clean"].decode()
        if number % 250_000 == 0:
            LOG.info("Read %s tweets while selecting the training text sample", number)
    return sample, seen


def build_tfidf(cfg, store):
    try:
        import sklearn
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from threadpoolctl import threadpool_limits
    except ImportError as error:
        raise RuntimeError('Install the optional text dependency with python -m pip install -e ".[tfidf]"') from error

    directory = resolve_path(cfg, cfg["preprocess"]["dataset_dir"])
    data = ForecastDataset(directory, "train", verify=True)
    source = data.manifest["spec"]
    arrays = data.arrays
    counts = arrays["bin_counts"]
    signature = data.manifest["signature"]
    output = directory / "tfidf"
    if output.exists():
        array, feature_signature = load_bin_features(directory, "tfidf", signature, len(counts))
        return {"path": str(output), "signature": feature_signature, "features": _component_names(array.shape[1])}

    dataset = source["dataset_id"]
    imported = require_manifest(store, dataset, "tweets")
    if cfg["data"]["dataset_id"] != dataset or imported["signature"] != source["tweet_import"]:
        raise ValueError("The stored tweets must match the dataset export")
    if isinstance(store, SQLiteStore) and cfg["storage"].get("sqlite_warm_cache", False):
        store.warm_file_cache()
    training = source["splits"]["train"]
    timezone = source["market"]["timezone"]
    sample, available = _sample_training_tweets(store, dataset, utc_us(training["start"], timezone),
                                                utc_us(training["end"], timezone))
    if not sample:
        raise ValueError("TF–IDF needs tweets in the training period")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=MAX_TERMS,
                                 token_pattern=TOKEN_PATTERN, sublinear_tf=True, dtype=np.float32)
    LOG.info("Fitting TF–IDF on %s training tweets", len(sample))
    matrix = vectorizer.fit_transform(sample)
    components = min(COMPONENTS, data.manifest["text_width"], *matrix.shape)
    reducer = TruncatedSVD(n_components=components, random_state=FIT_SEED)
    LOG.info("Fitting %s SVD components from %s terms", components, matrix.shape[1])
    with threadpool_limits(limits=4, user_api="blas"):
        reducer.fit(matrix)
    terms = matrix.shape[1]
    fitted = len(sample)
    del matrix, sample

    tickers = source["tickers"]
    bins_per_ticker, remainder = divmod(len(counts), len(tickers))
    if remainder:
        raise ValueError("Dataset bin layout does not match its ticker list")
    pooled = np.zeros((len(counts), components), dtype=np.float64)
    for index, ticker in enumerate(tickers):
        offset = index * bins_per_ticker
        bins = slice(offset, offset + bins_per_ticker)
        observed = np.zeros(bins_per_ticker, dtype=np.int64)
        LOG.info("Computing TF–IDF features for %s", ticker)
        for positions, texts in iter_bin_tweet_texts(cfg, store, ticker, arrays["bin_starts"][bins],
                                                      arrays["bin_ends"][bins]):
            vectors = reducer.transform(vectorizer.transform(texts))
            np.add.at(pooled[bins], positions, vectors)
            np.add.at(observed, positions, 1)
        if not np.array_equal(observed, counts[bins]):
            raise ValueError(f"TF–IDF tweet counts do not match the exported bins for {ticker}")
        pooled[bins] /= np.maximum(observed[:, None], 1)

    return save_bin_features(data, "tfidf", pooled, {
        "features": _component_names(components), "scikit_learn": sklearn.__version__,
        "tweet_import": source["tweet_import"], "fit_dates": training, "available_training_tweets": available,
        "fit_tweets": fitted, "fit_seed": FIT_SEED, "vocabulary_size": terms, "max_terms": MAX_TERMS,
        "ngram_range": [1, 2], "token_pattern": TOKEN_PATTERN, "min_df": 3, "sublinear_tf": True,
    })


def _component_names(components):
    return [f"svd_{index + 1}" for index in range(components)]
