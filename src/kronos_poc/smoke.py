"""Offline wiring check using synthetic data and tiny, RANDOM upstream models.

This exercises the real tokenizer/BERT/Kronos implementations, not forecast quality.
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np
import torch

from .config import from_us, load_config, write_json
from .embeddings import FinBertEncoder, embed_tweets
from .engine import evaluate_checkpoint, train_experiments
from .ingest import ingest_bars, ingest_tweets
from .kronos_backend import kronos_classes, source_identity
from .metrics import compare_predictions
from .prepare import build_dataset, session_intervals
from .storage import open_store


def synthetic_inputs(cfg):
    root = Path(cfg["_root"])
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    slots, off = session_intervals(cfg)
    with (data / "bars.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["symbol", "timestamp", "open", "high", "low", "close",
                                                   "volume", "vwap"])
        writer.writeheader()
        for ticker_number, ticker in enumerate(cfg["data"]["tickers"]):
            for i, slot in enumerate(slots):
                value = 100 + ticker_number * 20 + np.sin(i / 3 + ticker_number) + i / 100
                writer.writerow({"symbol": ticker, "timestamp": from_us(slot["start_us"]).isoformat(),
                                 "open": value, "high": value + .5, "low": value - .5,
                                 "close": value + .1 * np.cos(i + ticker_number),
                                 "volume": 1000 + i, "vwap": value})
    tweets, links = [], []
    tweet_id = 9007199254740993  # Above JavaScript's exact-integer range.
    for ticker in cfg["data"]["tickers"]:
        for i, slot in enumerate(slots):
            if i % 3 == 0:
                tweet_id += 1
                tweets.append({"tweet_id": str(tweet_id), "post_date": str((slot["start_us"] + 60_000_000)
                                                                                  // 1_000_000),
                               "body": f"${ticker} stock outlook is bullish today {i % 7}", "like_num": i * 99})
                links.append({"tweet_id": str(tweet_id), "ticker_symbol": ticker})
                if ticker == "GOOG":
                    links.append({"tweet_id": str(tweet_id), "ticker_symbol": "GOOGL"})
        for slot in off.values():
            if slot["coverage"]:
                tweet_id += 1
                tweets.append({"tweet_id": str(tweet_id), "post_date": str((slot["start_us"] + 60_000_000)
                                                                                  // 1_000_000),
                               "body": f"${ticker} overnight earnings news", "like_num": 999999})
                links.append({"tweet_id": str(tweet_id), "ticker_symbol": ticker})
    for name, fields, rows in [("Tweet.csv", ["tweet_id", "post_date", "body", "like_num"], tweets),
                                ("Company_Tweet.csv", ["tweet_id", "ticker_symbol"], links)]:
        with (data / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def smoke_config(directory, base_config):
    cfg = load_config(base_config)
    cfg["_root"] = str(Path(directory).resolve())
    source = Path(base_config).resolve().parent.parent / "vendor" / "Kronos"
    cfg["kronos"]["source_dir"] = str(source)
    cfg["data"].update({"dataset_id": "synthetic_smoke", "start": "2017-12-29", "end": "2018-01-11",
                        "tweet_csv": "data/Tweet.csv", "company_tweet_csv": "data/Company_Tweet.csv",
                        "market_csv": "data/bars.csv", "staging_db": "artifacts/mapping.sqlite"})
    cfg["storage"].update({"backend": "sqlite", "sqlite_path": "artifacts/offline.sqlite"})
    cfg["splits"] = {"train": {"start": "2018-01-02", "end": "2018-01-04"},
                     "validation": {"start": "2018-01-04", "end": "2018-01-08"},
                     "test": {"start": "2018-01-08", "end": "2018-01-11"}}
    cfg["preprocess"].update({"lookback_bars": 4, "token_batch_size": 64})
    cfg["kronos"]["device"] = "cpu"
    cfg["finbert"].update({"device": "cpu", "batch_size": 32, "max_length": 32})
    cfg["training"].update({"device": "cpu", "precision": "fp32", "batch_size": 3,
                            "accumulation_steps": 2, "epochs": 2, "max_train_samples": 7,
                            "num_workers": 0, "lora_rank": 2, "fusion_heads": 4})
    cfg["evaluation"].update({"sample_count": 2, "batch_size": 5, "max_samples": 10})
    return cfg


def tiny_components(cfg):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    torch.manual_seed(7)
    model_type, tokenizer_type = kronos_classes(cfg)
    tokenizer = tokenizer_type(d_in=6, d_model=16, n_heads=2, ff_dim=32, n_enc_layers=1, n_dec_layers=1,
                               ffn_dropout_p=0, attn_dropout_p=0, resid_dropout_p=0, s1_bits=3, s2_bits=3,
                               beta=.1, gamma0=1, gamma=1, zeta=.1, group_size=3)
    backbone = model_type(s1_bits=3, s2_bits=3, n_layers=1, d_model=16, n_heads=2, ff_dim=32,
                          ffn_dropout_p=0, attn_dropout_p=0, resid_dropout_p=0, token_dropout_p=0, learn_te=False)
    vocab = Path(cfg["_root"]) / "vocab.txt"
    vocab.parent.mkdir(parents=True, exist_ok=True)
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "$", "stock", "outlook",
                                "is", "bullish", "today", "overnight", "earnings", "news", "aapl", "amzn",
                                "goog", "msft", "tsla", "url", "@", "user"]) + "\n", encoding="utf-8")
    encoder = FinBertEncoder.__new__(FinBertEncoder)
    encoder.tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    encoder.model = BertModel(BertConfig(vocab_size=len(encoder.tokenizer), hidden_size=16,
                                         num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                                         max_position_embeddings=64)).eval().requires_grad_(False)
    encoder.device, encoder.width, encoder.max_length = torch.device("cpu"), 16, 32
    encoder.reference = {"id": "TEST_ONLY_RANDOM_BERT", "revision": "seed-7"}
    refs = {"model": {"id": "TEST_ONLY_RANDOM_KRONOS", "revision": "seed-7"},
            "tokenizer": {"id": "TEST_ONLY_RANDOM_TOKENIZER", "revision": "seed-7"},
            "source": source_identity(cfg)}
    return encoder, tokenizer, backbone, refs


def run_smoke(directory, base_config):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Smoke output must be a new or empty directory")
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cfg = smoke_config(directory, base_config)
    synthetic_inputs(cfg)
    encoder, tokenizer, backbone, refs = tiny_components(cfg)
    with open_store(cfg) as store:
        store.create_tables()
        imported = ingest_tweets(cfg, store)
        bars = ingest_bars(cfg, store)
        encoded = embed_tweets(cfg, store, encoder=encoder)
        prepared = build_dataset(cfg, store, tokenizer_bundle=(tokenizer, refs))
    runs = train_experiments(cfg, backbone_factory=lambda: copy.deepcopy(backbone), tokenizer=tokenizer)
    evaluations, paths = [], []
    for run in runs:
        summary = evaluate_checkpoint(cfg, Path(run["directory"]) / "best.pt", "test",
                                      backbone_factory=lambda: copy.deepcopy(backbone), tokenizer=tokenizer)
        evaluations.append(summary)
        paths.append(next(Path(run["directory"]).glob("predictions-test-*.csv")))
    result = {"warning": "SYNTHETIC DATA AND RANDOM TINY MODELS: wiring check only, not financial evidence",
              "tweet_counts": imported["counts"], "bar_counts": bars["counts"],
              "embedding_counts": encoded["counts"], "dataset": prepared, "runs": runs,
              "evaluations": evaluations, "comparison": compare_predictions(*paths)}
    write_json(directory / "smoke_summary.json", result)
    return result
