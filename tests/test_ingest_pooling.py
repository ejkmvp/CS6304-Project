import json

import numpy as np
import pytest

from kronos_poc.config import utc_us
from kronos_poc.embeddings import embed_tweets
from kronos_poc.ingest import clean_text, exact_id, ingest_tweets, normalize_bar
from kronos_poc.prepare import pool_ticker
from kronos_poc.storage import encode_json, key, open_store, time_key
from kronos_poc.tfidf import _sample_training_tweets


def test_ids_and_cleaning_preserve_cashtags():
    assert exact_id("9007199254740993") == "9007199254740993"
    with pytest.raises(ValueError):
        exact_id("9.007199254740993e15")
    assert clean_text("@Alice $AAPL &amp; $TSLA https://example.com/a") == "@user $AAPL & $TSLA URL"


def test_google_aliases_and_idempotent_import(cfg):
    root = __import__("pathlib").Path(cfg["_root"]) / "data"
    root.mkdir()
    (root / "Company_Tweet.csv").write_text("tweet_id,ticker_symbol\n9007199254740993,GOOG\n"
                                          "9007199254740993,GOOGL\n", encoding="utf-8")
    (root / "Tweet.csv").write_text("tweet_id,post_date,body\n9007199254740993,1514903400,$GOOG bullish\n",
                                    encoding="utf-8")
    with open_store(cfg) as store:
        store.create_tables()
        result = ingest_tweets(cfg, store)
        assert result["by_ticker"] == {"GOOG": 1}
        assert ingest_tweets(cfg, store) == result
        rows = list(store.scan_prefix("tweets", key("synthetic_smoke", "")))
        assert len(rows) == 1
        assert json.loads(rows[0][1][b"meta:json"])["tweet_id"] == "9007199254740993"
        assert len(list(store.scan_prefix("tweet_index", key("synthetic_smoke", "GOOG", "")))) == 1


def test_uniform_pooling_excludes_exact_right_boundary_and_likes(cfg):
    start = utc_us("2018-01-02T14:30:00Z")
    slots = [{"start_us": start, "end_us": start + 900_000_000, "kind": 0, "coverage": True},
             {"start_us": start + 900_000_000, "end_us": start + 1_800_000_000,
              "kind": 0, "coverage": True}]
    manifest = {"version": "test", "spec": {"width": 2, "dtype": "<f4"}}
    recent = np.zeros((2, 1, 2), dtype=np.float32)
    with open_store(cfg) as store:
        store.create_tables()
        for number, (delta, vector) in enumerate([(1, [1., 3.]), (2, [3., 1.]),
                                                  (900_000_000, [100., 100.])]):
            content = f"hash{number}"
            store.put("embeddings", key("test", content), {b"vector:cls": np.array(vector, dtype="<f4").tobytes()})
            store.put("tweet_index", key("synthetic_smoke", "AAPL", time_key(start + delta), number),
                      {b"meta:available_us": str(start + delta).encode(), b"ref:content_hash": content.encode(),
                       b"meta:likes": str(10 ** (number * 6)).encode()})
        means, counts = pool_ticker(cfg, store, "AAPL", slots, manifest, recent_tweets=recent)
    np.testing.assert_allclose(means, [[2., 2.], [100., 100.]])
    np.testing.assert_array_equal(counts, [2, 1])
    np.testing.assert_array_equal(recent[:, 0], [[3., 1.], [100., 100.]])


def test_tfidf_fit_sample_uses_only_training_availability(cfg):
    dataset = cfg["data"]["dataset_id"]
    start, end = 100, 200
    with open_store(cfg) as store:
        store.create_tables()
        for index, (available, text) in enumerate([
            (start - 1, "earlier"), (start, "first"), (end - 1, "last"), (end, "later")
        ]):
            store.put("tweets", key(dataset, index), {
                b"meta:json": encode_json({"available_us": available}), b"text:clean": text.encode(),
            })
        sample, eligible = _sample_training_tweets(store, dataset, start, end)
    assert sample == ["first", "last"]
    assert eligible == 2


def test_bar_timestamp_and_amount_proxy(cfg):
    row = {"timestamp": "2018-01-02T14:30:00Z", "symbol": "AAPL", "open": "100", "high": "102",
           "low": "99", "close": "101", "volume": "500", "vwap": "100.5"}
    normalized = normalize_bar(row, cfg)
    assert normalized["end_us"] - normalized["start_us"] == 900_000_000
    assert normalized["values"][-1] == 50250
    assert normalized["amount_method"] == "volume_times_vwap_proxy"
    row["volume"] = "-1"
    with pytest.raises(ValueError):
        normalize_bar(row, cfg)
    row.update({"volume": "100", "timestamp": "2018-01-02T14:31:00Z"})
    with pytest.raises(ValueError, match="15-minute boundaries"):
        normalize_bar(row, cfg)


def test_embedding_cache_uses_unique_text_not_stock_or_likes(cfg, components):
    encoder, _, _, _ = components
    with open_store(cfg) as store:
        store.create_tables()
        store.put_json("manifests", key("synthetic_smoke", "tweets"),
                       {"complete": True, "signature": "test-import"})
        for tweet_id in ("1", "2"):
            store.put("tweets", key("synthetic_smoke", tweet_id), {
                b"meta:json": encode_json({"content_hash": "same"}), b"text:clean": b"stock bullish"})
        result = embed_tweets(cfg, store, encoder)
        assert result["counts"]["unique_encoded"] == 1
        assert len(list(store.scan_prefix("embeddings", key(result["version"], "")))) == 1


def test_failed_import_cannot_change_settings_under_same_dataset_id(cfg):
    from kronos_poc.storage import claim_import
    with open_store(cfg) as store:
        store.create_tables()
        claim_import(store, "cohort", "tweets", "first-signature")
        with pytest.raises(ValueError, match="new data.dataset_id"):
            claim_import(store, "cohort", "tweets", "different-signature")
