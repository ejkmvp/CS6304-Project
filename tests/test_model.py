import copy

import pytest
import torch

from kronos_poc.kronos_backend import AdaptedKronos


def make_batch(width=16):
    return {"x_coarse": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]),
            "x_fine": torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]]),
            "target_coarse": torch.tensor([1, 2]), "target_fine": torch.tensor([3, 4]),
            "stamps": torch.tensor([[[30, 9, 1, 2, 1]] * 4] * 2),
            "social": torch.randn(2, 5, width), "social_counts": torch.tensor([[1, 2, 0, 3, 0], [0] * 5]),
            "social_kind": torch.tensor([[0, 0, 0, 0, 1]] * 2), "social_time": torch.ones(2, 5, 2),
            "mean": torch.ones(2, 6), "scale": torch.ones(2, 6), "target": torch.ones(2, 6)}


def test_zero_gate_matches_market_and_empty_tweets_are_finite(cfg, components):
    _, _, base, _ = components
    market = AdaptedKronos(copy.deepcopy(base), cfg, "market", 16).eval()
    tweets = AdaptedKronos(copy.deepcopy(base), cfg, "tweets", 16).eval()
    batch = make_batch()
    torch.testing.assert_close(market.context(batch), tweets.context(batch), rtol=0, atol=0)
    assert torch.isfinite(tweets.token_losses(batch)["token_ce"]).all()


def test_activity_fusion_zeros_only_the_text_input(cfg, components):
    _, _, base, _ = components
    tweets = AdaptedKronos(copy.deepcopy(base), cfg, "tweets", 16).eval()
    activity = AdaptedKronos(copy.deepcopy(base), cfg, "activity", 16).eval()
    with torch.no_grad():
        tweets.fusion.gate.fill_(0.5)
        activity.load_adapter(tweets.adapter_state())
        batch = make_batch()
        zeroed = {**batch, "social": torch.zeros_like(batch["social"])}
        expected = tweets.context(zeroed)
        torch.testing.assert_close(activity.context(batch), expected, rtol=0, atol=0)
        changed = {**batch, "social": torch.full_like(batch["social"], float("nan"))}
        torch.testing.assert_close(activity.context(changed), expected, rtol=0, atol=0)
        empty = {**batch, "social_counts": torch.zeros_like(batch["social_counts"])}
        assert not torch.equal(activity.context(empty)[0], expected[0])


def test_presence_fusion_preserves_bin_mask_and_ignores_count_magnitude(cfg, components):
    _, _, base, _ = components
    activity = AdaptedKronos(copy.deepcopy(base), cfg, "activity", 16).eval()
    presence = AdaptedKronos(copy.deepcopy(base), cfg, "presence", 16).eval()
    with torch.no_grad():
        activity.fusion.gate.fill_(0.5)
        presence.load_adapter(activity.adapter_state())
        batch = make_batch()
        magnitude = {**batch, "social_counts": batch["social_counts"] * 8}
        expected = presence.context(batch)
        torch.testing.assert_close(presence.context(magnitude), expected, rtol=0, atol=0)
        assert not torch.equal(activity.context(batch)[0], activity.context(magnitude)[0])
        empty = {**batch, "social_counts": torch.zeros_like(batch["social_counts"])}
        assert not torch.equal(presence.context(empty)[0], expected[0])


def test_wider_fusion_keeps_the_kronos_context_width(cfg, components):
    _, _, base, _ = components
    text_width, increase = 16, 8
    standard = AdaptedKronos(copy.deepcopy(base), cfg, "activity", text_width)
    cfg["training"]["fusion_hidden_width"] = base.d_model + increase
    wide = AdaptedKronos(copy.deepcopy(base), cfg, "activity", text_width)
    expected_increase = (text_width + 2 + 1 + base.d_model) * increase
    assert sum(p.numel() for p in wide.fusion.parameters()) - sum(
        p.numel() for p in standard.fusion.parameters()) == expected_increase
    assert wide.fusion.project[0].out_features == base.d_model + increase
    assert wide.fusion.project[-1].out_features == base.d_model
    assert wide.context(make_batch(text_width)).shape == standard.context(make_batch(text_width)).shape


def test_context_gate_starts_at_scalar_gate_and_can_learn(cfg, components):
    _, _, base, _ = components
    ordinary = AdaptedKronos(copy.deepcopy(base), cfg, "activity", 16).eval()
    cfg["training"]["fusion_context_gate"] = True
    gated = AdaptedKronos(copy.deepcopy(base), cfg, "activity", 16).eval()
    state = {**gated.adapter_state(), **ordinary.adapter_state()}
    gated.load_adapter(state)
    batch = make_batch()
    torch.testing.assert_close(gated.context(batch), ordinary.context(batch), rtol=0, atol=0)
    assert gated.fusion.context_gate.weight.numel() == base.d_model
    gated.context(batch)[0, -1].square().sum().backward()
    assert torch.count_nonzero(gated.fusion.context_gate.weight.grad)
    with torch.no_grad():
        gated.fusion.context_gate.weight.add_(gated.fusion.context_gate.weight.grad.sign())
    assert not torch.equal(gated.context(batch)[0], ordinary.context(batch)[0])


@pytest.mark.parametrize("arm", ["sentiment", "tfidf"])
def test_text_feature_arm_pads_features_for_the_existing_fusion(cfg, components, arm):
    _, _, base, _ = components
    tweets = AdaptedKronos(copy.deepcopy(base), cfg, "tweets", 16).eval()
    model = AdaptedKronos(copy.deepcopy(base), cfg, arm, 16).eval()
    with torch.no_grad():
        tweets.fusion.gate.fill_(0.5)
        model.load_adapter(tweets.adapter_state())
        batch = make_batch()
        metrics = torch.rand(2, 5, 5)
        expected = tweets.context({**batch, "social": torch.nn.functional.pad(metrics, (0, 11))})
        batch.pop("social")
        torch.testing.assert_close(model.context({**batch, arm: metrics}), expected, rtol=0, atol=0)


def test_only_adapters_receive_gradients(cfg, components):
    _, _, base, _ = components
    model = AdaptedKronos(copy.deepcopy(base), cfg, "tweets", 16).train()
    model.token_losses(make_batch())["token_ce"].mean().backward()
    trained = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert trained and all("fusion" in name or name.endswith(("a.weight", "b.weight")) for name in trained)
    assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in trained.values())
    assert model.fusion.gate.grad is not None


def test_learned_tweet_pooling_starts_uniform_and_receives_forecast_gradients(cfg, components):
    _, _, base, _ = components
    torch.manual_seed(17)
    uniform = AdaptedKronos(copy.deepcopy(base), cfg, "tweets_uniform", 16).eval()
    torch.manual_seed(17)
    learned = AdaptedKronos(copy.deepcopy(base), cfg, "tweets_learned", 16).eval()
    with torch.no_grad():
        uniform.fusion.gate.fill_(0.5)
        learned.fusion.gate.fill_(0.5)
    batch = make_batch()
    batch["tweet_mask"] = torch.arange(3) < batch["social_counts"].unsqueeze(-1)
    batch["tweet_vectors"] = torch.randn(2, 5, 3, 16).masked_fill(~batch["tweet_mask"].unsqueeze(-1), float("nan"))
    torch.testing.assert_close(learned.context(batch), uniform.context(batch), rtol=0, atol=0)
    losses = learned.token_losses(batch, generator=torch.Generator().manual_seed(9))["token_ce"]
    assert torch.isfinite(losses).all()
    losses.mean().backward()
    assert torch.count_nonzero(learned.tweet_pooling.market_projection.weight.grad)


def test_generation_never_reads_targets(cfg, components):
    _, tokenizer, base, _ = components
    model = AdaptedKronos(copy.deepcopy(base), cfg, "tweets", 16).eval()
    batch = make_batch()
    first = model.forecast(batch, tokenizer, cfg["evaluation"], torch.Generator().manual_seed(9))
    batch["target_coarse"] = torch.tensor([7, 7])
    batch["target_fine"] = torch.tensor([7, 7])
    batch["target"] = torch.full((2, 6), 1e30)
    second = model.forecast(batch, tokenizer, cfg["evaluation"], torch.Generator().manual_seed(9))
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_tokenizer_inputs_are_causal(cfg, components):
    _, tokenizer, _, _ = components
    tokenizer.eval()
    history = torch.randn(2, 4, 6)
    prefix = tokenizer.encode(history, half=True)
    full = tokenizer.encode(torch.cat([history, torch.randn(2, 1, 6) * 100], dim=1), half=True)
    for first, second in zip(prefix, full):
        torch.testing.assert_close(first, second[:, :-1], rtol=0, atol=0)
