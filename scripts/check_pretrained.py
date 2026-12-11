"""Download/load configured pretrained models and check one synthetic forward/backward pass."""
import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from kronos_poc.config import load_config, write_json  # noqa: E402
from kronos_poc.embeddings import FinBertEncoder  # noqa: E402
from kronos_poc.kronos_backend import AdaptedKronos, choose_device, load_backbone, load_tokenizer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/poc.yaml")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--output", default="artifacts/pretrained_check.json")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    encoder = FinBertEncoder(cfg)
    vectors = encoder.encode(["$AAPL reports strong earnings and revenue growth.",
                              "$TSLA shares declined after the earnings report."])
    text_width, text_reference = encoder.width, encoder.reference
    assert vectors.shape == (2, text_width) and np.isfinite(vectors).all()
    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tokenizer, refs = load_tokenizer(cfg)
    device = choose_device(cfg["training"]["device"])
    tokenizer = tokenizer.to(device).eval().requires_grad_(False)
    lookback = cfg["preprocess"]["lookback_bars"]
    with torch.no_grad():
        inputs = tokenizer.encode(torch.randn(2, lookback, 6, device=device), half=True)
        targets = tokenizer.encode(torch.randn(2, lookback + 1, 6, device=device), half=True)
    slots = lookback + 1
    batch = {
        "x_coarse": inputs[0], "x_fine": inputs[1],
        "target_coarse": targets[0][:, -1], "target_fine": targets[1][:, -1],
        "stamps": torch.tensor([[[30, 9, 1, 2, 1]] * lookback] * 2, device=device),
        "social": torch.from_numpy(vectors).to(device)[:, None, :].expand(-1, slots, -1),
        "social_counts": torch.ones(2, slots, dtype=torch.int64, device=device),
        "social_kind": torch.tensor([[0] * lookback + [1]] * 2, device=device),
        "social_time": torch.ones(2, slots, 2, device=device),
        "mean": torch.ones(2, 6, device=device), "scale": torch.ones(2, 6, device=device),
    }
    results = []
    for arm in ("market", "tweets"):
        backbone = load_backbone(cfg, refs)
        model = AdaptedKronos(backbone, cfg, arm, text_width).to(device).train()
        losses = model.token_losses(batch)
        loss = losses["token_ce"].mean()
        loss.backward()
        assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)
        assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                   if parameter.grad is not None)
        model.eval()
        decoding = {**cfg["evaluation"], "sample_count": 2}
        candle = model.forecast(batch, tokenizer, decoding, torch.Generator(device=device).manual_seed(1))
        assert candle.shape == (2, 6) and torch.isfinite(candle).all()
        results.append({"arm": arm, "finite_loss": bool(torch.isfinite(loss)),
                        "forecast_shape": list(candle.shape), "backward_finite": True,
                        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)})
        del loss, losses, candle, model, backbone
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result = {"purpose": "pretrained interface check on SYNTHETIC inputs; not a financial evaluation",
              "finbert_reference": text_reference, "kronos_references": refs,
              "device": str(device), "torch": str(torch.__version__), "results": results}
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
