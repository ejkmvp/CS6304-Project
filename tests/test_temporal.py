import numpy as np

from kronos_poc.config import utc_us
from kronos_poc.prepare import normalize_window, session_intervals, split_for_target


def test_normalization_does_not_use_the_target():
    history = np.arange(24 * 6, dtype=float).reshape(24, 6) + 1
    first = normalize_window(history, np.ones(6), 1e-5, 5)
    second = normalize_window(history, np.full(6, 1e20), 1e-5, 5)
    for index in (0, 2, 3):
        np.testing.assert_array_equal(first[index], second[index])
    assert np.all(abs(second[1]) <= 5)


def test_half_open_splits_require_whole_target_interval(cfg):
    start = utc_us("2018-01-04", "America/New_York")
    assert split_for_target(cfg, start, start + 900_000_000) == 1
    assert split_for_target(cfg, start - 450_000_000, start + 450_000_000) is None


def test_weekend_off_hours_and_actual_early_close(cfg):
    regular, off = session_intervals(cfg)
    monday = off["2018-01-08"]
    assert monday["end_us"] - monday["start_us"] > 60 * 60 * 60 * 1_000_000
    assert monday["coverage"]
    assert len([slot for slot in regular if slot["session"] == "2018-01-08"]) == 26
    cfg["data"].update({"start": "2018-11-22", "end": "2018-11-24"})
    regular, _ = session_intervals(cfg)
    assert len(regular) == 14  # Friday after Thanksgiving: 09:30 to 13:00 ET.


def test_dst_changes_utc_open_without_changing_local_schedule(cfg):
    cfg["data"].update({"start": "2018-03-09", "end": "2018-03-13"})
    regular, _ = session_intervals(cfg)
    friday = next(slot for slot in regular if slot["session"] == "2018-03-09")
    monday = next(slot for slot in regular if slot["session"] == "2018-03-12")
    assert friday["start_us"] == utc_us("2018-03-09T14:30:00Z")
    assert monday["start_us"] == utc_us("2018-03-12T13:30:00Z")
