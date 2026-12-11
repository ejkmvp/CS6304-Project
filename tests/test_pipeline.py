import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kronos_poc.config import from_us
from kronos_poc.metrics import compare_predictions
from kronos_poc.prepare import ForecastDataset
from kronos_poc.smoke import run_smoke


@pytest.fixture(scope="module")
def smoke_result(tmp_path_factory):
    output = tmp_path_factory.mktemp("full-pipeline")
    config = Path(__file__).resolve().parents[1] / "configs" / "poc.yaml"
    result = run_smoke(output, config)
    return output, result


def test_complete_ingestion_encoding_training_and_checkpoint_reload(smoke_result):
    _, result = smoke_result
    assert result["tweet_counts"]["retained_tweets"] > 0
    assert result["embedding_counts"]["unique_encoded"] > 0
    assert len(result["runs"]) == 2
    assert result["comparison"]["paired_samples"] == 10
    for evaluation in result["evaluations"]:
        assert evaluation["initialization"] == "test_factory"
        assert np.isfinite(evaluation["macro"]["token_ce"])
        assert evaluation["stocks"] == 5
        assert evaluation["rank_ic_cutoffs"] == 2


def test_no_overnight_targets_and_all_slots_precede_cutoff(smoke_result):
    output, _ = smoke_result
    data = ForecastDataset(output / "artifacts/dataset", "test", verify=True)
    for i in range(len(data)):
        row = data[i]
        cutoff = from_us(int(row["cutoff_us"]))
        target_end = from_us(int(row["target_end_us"]))
        assert target_end - cutoff == pd.Timedelta(minutes=15)
        assert cutoff.tz_convert("America/New_York").date() == target_end.tz_convert("America/New_York").date()
        assert (row["social_time"] >= 0).all()


def test_dataset_checksum_rejects_corrupted_arrays(smoke_result, tmp_path):
    import shutil
    output, _ = smoke_result
    destination = tmp_path / "copy"
    shutil.copytree(output / "artifacts/dataset", destination)
    with (destination / "target.npy").open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ForecastDataset(destination, "test", verify=True)


def test_text_swap_changes_only_pooled_text_after_worker_reload(smoke_result):
    output, _ = smoke_result
    data = ForecastDataset(output / "artifacts/dataset", "validation")
    arrays = data.arrays
    slots = arrays["social_index"][data.indices[0]]
    occupied = np.flatnonzero(arrays["bin_counts"][slots])
    text = arrays["bin_means"]
    target = slots[occupied[0]]
    donor = np.flatnonzero(np.any(text != text[target], axis=1))[0]
    swapped = copy.copy(data)
    swapped.pooled_text_sources = np.arange(len(text))
    swapped.pooled_text_sources[target] = donor
    reloaded = pickle.loads(pickle.dumps(swapped))
    expected, actual = data[0], reloaded[0]
    for key in expected.keys() - {"social"}:
        np.testing.assert_array_equal(actual[key], expected[key])
    np.testing.assert_array_equal(actual["social"], text[swapped.pooled_text_sources[slots]])
    assert not np.array_equal(actual["social"], expected["social"])


def test_compare_rejects_different_forecast_origins(smoke_result, tmp_path):
    _, result = smoke_result
    market, tweets = [next(Path(run["directory"]).glob("predictions-test-*.csv")) for run in result["runs"]]
    altered = pd.read_csv(tweets).iloc[1:]
    altered.to_csv(tmp_path / "incomplete.csv", index=False)
    with pytest.raises(ValueError, match="identical forecast origins"):
        compare_predictions(market, tmp_path / "incomplete.csv")


def test_missing_market_bar_rejects_affected_windows(cfg, components):
    from kronos_poc.embeddings import embed_tweets
    from kronos_poc.ingest import ingest_bars, ingest_tweets
    from kronos_poc.prepare import build_dataset
    from kronos_poc.smoke import synthetic_inputs
    from kronos_poc.storage import open_store

    synthetic_inputs(cfg)
    path = Path(cfg["_root"]) / "data/bars.csv"
    frame = pd.read_csv(path)
    keep = ~((frame.symbol == "AAPL") & (frame.timestamp == "2018-01-02T14:30:00+00:00"))
    assert int((~keep).sum()) == 1
    frame.loc[keep].to_csv(path, index=False)
    encoder, tokenizer, _, refs = components
    cfg["preprocess"]["tweets_per_bin"] = 2
    with open_store(cfg) as store:
        store.create_tables()
        ingest_tweets(cfg, store)
        ingest_bars(cfg, store)
        embed_tweets(cfg, store, encoder=encoder)
        result = build_dataset(cfg, store, tokenizer_bundle=(tokenizer, refs))
    quality = result["quality_by_ticker"]["AAPL"]
    assert quality["missing_regular_bars"] == 1
    assert quality["windows_rejected_missing_market"] > 0
    data = ForecastDataset(result["path"], "validation", verify=True, include_tweet_vectors=True)
    sample = data[0]
    assert sample["tweet_vectors"].shape[-2] == 2
    np.testing.assert_array_equal(sample["tweet_mask"].sum(dim=1), sample["social_counts"].clamp(max=2))
