from types import SimpleNamespace

import numpy as np

from kronos_poc.config import utc_us
from kronos_poc.text_swap import matched_text_sources


def test_text_swap_uses_earlier_local_time_matches_and_preserves_empty_bins():
    ends = np.array([utc_us(value) for value in (
        "2019-02-01T15:00:00Z",  # Too old.
        "2019-03-05T15:00:00Z",  # Different duration.
        "2019-03-06T15:00:00Z",  # Too few tweets.
        "2019-03-07T15:00:00Z",  # The only eligible donor, at 10 a.m. local time.
        "2019-03-08T14:45:00Z",  # Different minute.
        "2019-03-08T15:00:00Z",  # Different bin kind.
        "2019-03-11T14:00:00Z",  # Target, after the daylight saving transition.
        "2019-03-11T14:15:00Z",  # Empty.
        "2019-03-12T14:00:00Z",  # Future.
    )])
    counts = [8, 8, 2, 6, 8, 8, 8, 0, 8]
    durations = np.array([15, 30, 15, 15, 15, 15, 15, 15, 15])
    kinds = [0, 0, 0, 0, 0, 1, 0, 0, 0]
    other_stock = [0] * 6 + [8, 0, 8]
    slots = np.array([[6, 7], [len(ends) + 6, len(ends) + 7]])
    data = SimpleNamespace(
        arrays={"bin_ends": np.tile(ends, 2), "bin_counts": np.array(counts + other_stock),
                "bin_starts": np.tile(ends - durations * 60_000_000, 2), "bin_kinds": np.array(kinds * 2),
                "social_index": slots},
        manifest={"spec": {"tickers": ["AAPL", "MSFT"], "market": {"timezone": "America/New_York"}}},
        indices=np.arange(2),
    )
    expected = np.arange(len(counts) * 2)
    expected[6] = 3
    np.testing.assert_array_equal(matched_text_sources(data, seed=42), expected)
