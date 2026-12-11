from __future__ import annotations

import json
import logging
from contextlib import nullcontext

import numpy as np
import torch

from .config import fingerprint
from .ingest import CLEANING_VERSION
from .kronos_backend import choose_device, model_reference, pretrained_kwargs
from .storage import encode_json, key, require_manifest

LOG = logging.getLogger(__name__)


class FinBertEncoder:
    def __init__(self, cfg):
        from transformers import AutoModel, AutoTokenizer

        fc = cfg["finbert"]
        self.reference = model_reference(cfg, fc["model_id"], fc["revision"], fc["local_files_only"])
        kwargs = pretrained_kwargs(cfg, self.reference, fc["local_files_only"])
        self.tokenizer = AutoTokenizer.from_pretrained(self.reference["id"], **kwargs)
        self.model = AutoModel.from_pretrained(self.reference["id"], **kwargs).eval().requires_grad_(False)
        self.device = choose_device(fc["device"])
        self.precision = fc["precision"] if self.device.type == "cuda" else "fp32"
        if self.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support BF16; use finbert.precision=fp16 or fp32")
        self.model.to(self.device)
        self.width = self.model.config.hidden_size
        self.max_length = fc["max_length"]

    @torch.inference_mode()
    def encode(self, texts):
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                max_length=self.max_length)
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        precision = getattr(self, "precision", "fp32")
        context = (torch.autocast("cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
                   if self.device.type == "cuda" and precision != "fp32" else nullcontext())
        with context:
            vectors = self.model(**inputs).last_hidden_state[:, 0, :]
        return vectors.float().cpu().numpy()


def embed_tweets(cfg, store, encoder=None):
    dataset = cfg["data"]["dataset_id"]
    imported = require_manifest(store, dataset, "tweets")
    encoder = encoder or FinBertEncoder(cfg)
    dtype = np.dtype(cfg["finbert"]["storage_dtype"]).newbyteorder("<")
    if dtype.name not in {"float16", "float32"}:
        raise ValueError("Embedding storage dtype must be float16 or float32")
    spec = {"reference": encoder.reference, "width": encoder.width, "dtype": dtype.str,
            "max_length": cfg["finbert"]["max_length"], "pooling": "last_hidden_state_CLS",
            "cleaning_version": CLEANING_VERSION,
            "compute_precision": getattr(encoder, "precision", "fp32"), "device_type": encoder.device.type}
    version = fingerprint(spec)
    manifest_row = key(dataset, "embeddings")
    previous = store.get_json("manifests", manifest_row)
    if previous and previous.get("complete") and previous["version"] == version \
            and previous["tweet_import"] == imported["signature"]:
        return previous
    store.put_json("manifests", manifest_row, {"version": version, "complete": False})
    pending, counters = {}, {"tweets_scanned": 0, "unique_encoded": 0, "cache_hits": 0}

    def flush():
        if not pending:
            return
        keys = {content: key(version, content) for content in pending}
        cached = store.rows("embeddings", list(keys.values()), columns=[b"vector:cls"])
        needed = [content for content, row in keys.items() if not cached.get(row, {}).get(b"vector:cls")]
        counters["cache_hits"] += len(pending) - len(needed)
        if needed:
            vectors = np.asarray(encoder.encode([pending[content] for content in needed]), dtype=np.float32)
            if vectors.shape != (len(needed), encoder.width) or not np.isfinite(vectors).all():
                raise ValueError("FinBERT returned invalid embeddings")
            for content, vector in zip(needed, vectors):
                store.put("embeddings", keys[content], {b"vector:cls": vector.astype(dtype).tobytes(),
                                                       b"meta:json": encode_json(spec)})
            counters["unique_encoded"] += len(needed)
        pending.clear()

    for _, columns in store.scan_prefix("tweets", key(dataset, "")):
        meta = json.loads(columns[b"meta:json"])
        pending[meta["content_hash"]] = columns[b"text:clean"].decode("utf-8")
        counters["tweets_scanned"] += 1
        if len(pending) >= cfg["finbert"]["batch_size"]:
            flush()
        if counters["tweets_scanned"] % 10000 == 0:
            LOG.info("Embedding progress: %s", counters)
    flush()
    result = {"version": version, "complete": True, "spec": spec,
              "tweet_import": imported["signature"], "counts": counters}
    store.flush()
    store.put_json("manifests", manifest_row, result)
    store.flush()
    return result
