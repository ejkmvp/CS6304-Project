from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .config import CAPPED_TWEET_ARMS, EXPERIMENT_ARMS, TEXT_FEATURE_ARMS, file_sha256, resolve_path


def choose_device(value="auto") -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; install a CUDA-enabled PyTorch build or use cpu")
    return result


def source_identity(cfg):
    root = resolve_path(cfg, cfg["kronos"]["source_dir"]).resolve()
    paths = [root / "model" / name for name in ("__init__.py", "kronos.py", "module.py")]
    if not all(path.exists() for path in paths):
        raise FileNotFoundError(f"Kronos source missing at {root}; run scripts/setup_kronos.py")
    hashes = {path.name: file_sha256(path) for path in paths}
    lock_path = root.parent / "kronos_source_lock.json"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock["commit"] != cfg["kronos"]["source_commit"] or lock["files"] != hashes:
            raise ValueError("Kronos source differs from vendor lock/config pin; inspect it before continuing")
    else:
        raise FileNotFoundError(f"Missing {lock_path}; run scripts/setup_kronos.py to verify the source pin")
    return {"commit": cfg["kronos"]["source_commit"], "files": hashes}


def kronos_classes(cfg):
    source_identity(cfg)
    root = resolve_path(cfg, cfg["kronos"]["source_dir"]).resolve()
    existing = sys.modules.get("model")
    if existing is not None and not Path(existing.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Another package named 'model' is already imported; use a fresh Python process")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("model")
    return module.Kronos, module.KronosTokenizer


def model_reference(cfg, model_id, revision, local_files_only=False):
    from huggingface_hub import hf_hub_download

    local = Path(model_id)
    if local.is_dir():
        config = local / "config.json"
        return {"id": str(local.resolve()), "revision": "local:" + file_sha256(config)}
    cache = resolve_path(cfg, "artifacts/huggingface")
    config = Path(hf_hub_download(model_id, "config.json", revision=revision, cache_dir=cache,
                                 local_files_only=local_files_only))
    # hf_hub_download returns .../snapshots/<immutable commit>/config.json.
    resolved = config.parent.name
    return {"id": model_id, "revision": resolved}


def pretrained_kwargs(cfg, reference, local_files_only):
    kwargs = {"cache_dir": str(resolve_path(cfg, "artifacts/huggingface")),
              "local_files_only": local_files_only}
    if not reference["revision"].startswith("local:"):
        kwargs["revision"] = reference["revision"]
    return kwargs


def load_tokenizer(cfg):
    _, tokenizer_type = kronos_classes(cfg)
    kc = cfg["kronos"]
    reference = model_reference(cfg, kc["tokenizer_id"], kc["tokenizer_revision"], kc["local_files_only"])
    tokenizer = tokenizer_type.from_pretrained(reference["id"],
                                               **pretrained_kwargs(cfg, reference, kc["local_files_only"]))
    tokenizer.eval().requires_grad_(False)
    model_ref = model_reference(cfg, kc["model_id"], kc["model_revision"], kc["local_files_only"])
    return tokenizer, {"tokenizer": reference, "model": model_ref, "source": source_identity(cfg)}


def load_backbone(cfg, refs):
    model_type, _ = kronos_classes(cfg)
    if refs["source"] != source_identity(cfg):
        raise ValueError("Dataset and current Kronos source fingerprints differ")
    if cfg["kronos"]["model_id"] != refs["model"]["id"]:
        raise ValueError("Configured model ID differs from dataset manifest")
    return model_type.from_pretrained(refs["model"]["id"],
                                      **pretrained_kwargs(cfg, refs["model"], cfg["kronos"]["local_files_only"]))


def load_pinned_tokenizer(cfg, refs):
    _, tokenizer_type = kronos_classes(cfg)
    return tokenizer_type.from_pretrained(refs["tokenizer"]["id"],
                                          **pretrained_kwargs(cfg, refs["tokenizer"],
                                                              cfg["kronos"]["local_files_only"])).eval().requires_grad_(False)


class LoRALinear(nn.Module):
    def __init__(self, original: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.original = original.requires_grad_(False)
        self.a = nn.Linear(original.in_features, rank, bias=False)
        self.b = nn.Linear(rank, original.out_features, bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, inputs):
        return self.original(inputs) + self.b(self.a(self.dropout(inputs))) * self.scale


class TweetPooling(nn.Module):
    def __init__(self, text_width, model_width, *, learned):
        super().__init__()
        self.learned = learned
        if learned:
            self.market_projection = nn.Linear(model_width, 64, bias=False)
            self.tweet_projection = nn.Linear(text_width, 64, bias=False)
            nn.init.zeros_(self.market_projection.weight)

    def forward(self, context, vectors, mask):
        values = vectors.masked_fill(~mask.unsqueeze(-1), 0)
        if self.learned:
            query = self.market_projection(context[:, -1]).float()
            keys = self.tweet_projection(values.to(context.dtype)).float()
            scores = (keys * query[:, None, None, :]).sum(dim=-1) / math.sqrt(keys.shape[-1])
        else:
            scores = torch.zeros_like(mask, dtype=torch.float32)
        scores = scores.masked_fill(~mask, -torch.inf)
        scores = torch.where(mask.any(dim=-1, keepdim=True), scores, 0.0)
        weights = scores.softmax(dim=-1).masked_fill(~mask, 0.0)
        return (weights.unsqueeze(-1) * values.float()).sum(dim=-2).to(context.dtype)


class TweetFusion(nn.Module):
    def __init__(self, text_width, model_width, heads, dropout, *, hidden_width=None, use_text=True,
                 use_counts=True, use_context_gate=False):
        super().__init__()
        self.use_text = use_text
        self.use_counts = use_counts
        width = model_width if hidden_width is None else hidden_width
        self.project = nn.Sequential(nn.Linear(text_width + 2, width), nn.GELU(),
                                     nn.Linear(width, model_width))
        self.kind_embedding = nn.Embedding(2, model_width)
        self.time_project = nn.Linear(2, model_width, bias=False)
        self.query_norm = nn.LayerNorm(model_width)
        self.key_norm = nn.LayerNorm(model_width)
        self.attention = nn.MultiheadAttention(model_width, heads, dropout=dropout, batch_first=True)
        self.null_key = nn.Parameter(torch.zeros(1, 1, model_width))
        self.gate = nn.Parameter(torch.zeros(()))
        self.context_gate = nn.Linear(model_width, 1, bias=False) if use_context_gate else None
        if self.context_gate is not None:
            nn.init.zeros_(self.context_gate.weight)

    def forward(self, context, batch, pooled_text=None):
        counts = batch["social_counts"].to(context.dtype)
        valid = counts > 0
        text = batch["social"] if pooled_text is None else pooled_text
        text = text.to(context.dtype) if self.use_text else torch.zeros_like(text, dtype=context.dtype)
        log_counts = torch.log1p(counts) if self.use_counts else torch.zeros_like(counts)
        features = torch.cat([text, valid.unsqueeze(-1).to(context.dtype), log_counts.unsqueeze(-1)], dim=-1)
        projected = self.project(features)
        projected = projected + self.kind_embedding(batch["social_kind"].long())
        projected = projected + self.time_project(batch["social_time"].to(context.dtype))
        null = self.null_key.expand(context.shape[0], -1, -1)
        keys = torch.cat([projected, null], dim=1)
        # True in a MultiheadAttention padding mask means ignore. Null is enabled ONLY for empty inputs.
        padding = torch.cat([~valid, valid.any(dim=1, keepdim=True)], dim=1)
        query = self.query_norm(context[:, -1:, :])
        keys = self.key_norm(keys)
        update, _ = self.attention(query, keys, keys, key_padding_mask=padding, need_weights=False)
        gate_logit = self.gate if self.context_gate is None else self.gate + self.context_gate(query)
        final = context[:, -1:, :] + torch.tanh(gate_logit) * update
        return torch.cat([context[:, :-1, :], final], dim=1)


def categorical_sample(logits, generator=None, temperature=1.0, top_k=0, top_p=1.0):
    shape = logits.shape[:-1]
    values = logits.float().reshape(-1, logits.shape[-1]) / temperature
    if top_k > 0:
        threshold = torch.topk(values, min(top_k, values.shape[-1]), dim=-1).values[:, -1:]
        values = values.masked_fill(values < threshold, -torch.inf)
    if top_p < 1:
        ordered, indices = values.sort(descending=True, dim=-1)
        remove = torch.softmax(ordered, dim=-1).cumsum(dim=-1) > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        mask = torch.zeros_like(remove).scatter(1, indices, remove)
        values = values.masked_fill(mask, -torch.inf)
    sampled = torch.multinomial(torch.softmax(values, dim=-1), 1, generator=generator)
    return sampled.reshape(shape)


class AdaptedKronos(nn.Module):
    def __init__(self, backbone, cfg, arm, text_width):
        super().__init__()
        if arm not in EXPERIMENT_ARMS:
            raise ValueError(f"Unknown experiment arm {arm}")
        self.backbone = backbone.requires_grad_(False)
        self.arm = arm
        self.text_width = text_width
        tc = cfg["training"]
        for layer in self.backbone.transformer:
            for name in ("q_proj", "v_proj"):
                original = getattr(layer.self_attn, name)
                setattr(layer.self_attn, name, LoRALinear(original, tc["lora_rank"], tc["lora_alpha"],
                                                        tc["lora_dropout"]))
        self.fusion = (TweetFusion(text_width, backbone.d_model, tc["fusion_heads"], tc["fusion_dropout"],
                                   hidden_width=tc.get("fusion_hidden_width"),
                                   use_context_gate=tc.get("fusion_context_gate", False),
                                   use_text=arm not in ("activity", "presence"),
                                   use_counts=arm != "presence") if arm != "market" else None)
        self.tweet_pooling = (TweetPooling(text_width, backbone.d_model, learned=arm == "tweets_learned")
                              if arm in CAPPED_TWEET_ARMS else None)

    def context(self, batch):
        _, hidden = self.backbone.decode_s1(batch["x_coarse"].long(), batch["x_fine"].long(),
                                            batch["stamps"])
        if self.fusion is None:
            return hidden
        pooled_text = None
        if self.arm in TEXT_FEATURE_ARMS:
            features = batch[self.arm]
            pooled_text = F.pad(features, (0, self.text_width - features.shape[-1]))
        elif self.tweet_pooling is not None:
            pooled_text = self.tweet_pooling(hidden, batch["tweet_vectors"], batch["tweet_mask"])
        return self.fusion(hidden, batch, pooled_text)

    def token_losses(self, batch, generator=None):
        context = self.context(batch)
        coarse = self.backbone.head(context)
        # Same sampled-coarse convention as upstream training; only the LAST position is supervised.
        condition = categorical_sample(coarse.detach(), generator=generator)
        fine = self.backbone.decode_s2(context, condition)[:, -1, :]
        coarse_ce = F.cross_entropy(coarse[:, -1, :].float(), batch["target_coarse"].long(), reduction="none")
        fine_ce = F.cross_entropy(fine.float(), batch["target_fine"].long(), reduction="none")
        return {"token_ce": (coarse_ce + fine_ce) / 2, "coarse_ce": coarse_ce, "fine_ce": fine_ce}

    @torch.no_grad()
    def forecast(self, batch, tokenizer, evaluation, generator=None):
        # Ground-truth targets are intentionally not referenced anywhere in this generation path.
        n = evaluation["sample_count"]
        context = self.context(batch).repeat_interleave(n, dim=0)
        coarse_logits = self.backbone.head(context)
        options = {"generator": generator, "temperature": evaluation["temperature"],
                   "top_k": evaluation["top_k"], "top_p": evaluation["top_p"]}
        coarse_ids = categorical_sample(coarse_logits, **options)
        fine_logits = self.backbone.decode_s2(context, coarse_ids)[:, -1, :]
        fine_ids = categorical_sample(fine_logits, **options)
        history_c = batch["x_coarse"].long().repeat_interleave(n, dim=0)
        history_f = batch["x_fine"].long().repeat_interleave(n, dim=0)
        generated = [torch.cat([history_c, coarse_ids[:, -1:]], dim=1),
                     torch.cat([history_f, fine_ids[:, None]], dim=1)]
        decoded = tokenizer.decode(generated, half=True)[:, -1, :].float()
        scale = batch["scale"].float().repeat_interleave(n, dim=0)
        mean = batch["mean"].float().repeat_interleave(n, dim=0)
        candles = (decoded * scale + mean).reshape(-1, n, 6)
        return candles.mean(dim=1)

    def adapter_state(self):
        state = self.state_dict()
        return {name: state[name].detach().cpu() for name, parameter in self.named_parameters()
                if parameter.requires_grad}

    def load_adapter(self, state):
        expected = {name for name, parameter in self.named_parameters() if parameter.requires_grad}
        if set(state) != expected:
            raise ValueError("Checkpoint adapter keys do not match the selected arm/architecture")
        self.load_state_dict(state, strict=False)
