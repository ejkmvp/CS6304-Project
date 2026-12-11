import numpy as np
import pytest

from kronos_poc.opening_controls import _premarket_window
from kronos_poc.opening_quotes import _quote_weight, reported_move_bp
from kronos_poc.prepare import MINUTE_US


@pytest.mark.parametrize(("text", "ticker", "expected"), [
    ("$TSLA up 3.5% premarket to $301.50", "TSLA", 350),
    ("In premarket trading, $TSLA shares were lower 0.3%.", "TSLA", -30),
    ("$GOOGL −1.2% pre-market", "GOOG", -120),
    ("$AAPL +2% and $AMD -3.1% premarket", "AAPL", None),
    ("$AAPL +12% upside to analyst target on Friday #premarket", "AAPL", None),
    ("$AAPL up 2% after the opening bell", "AAPL", None),
    ("$TSLA premarket down 2.2% but now up 0.4%", "TSLA", None),
])
def test_premarket_extraction_binds_direction_and_magnitude_to_one_stock(text, ticker, expected):
    assert reported_move_bp(text, ticker, {"GOOGL": "GOOG"}) == expected


def test_quote_weight_uses_only_rows_with_reported_moves():
    actual = np.array([80.0, -80.0, -300.0, 10_000.0])
    quotes = np.array([100.0, -100.0, 10.0, 0.0])
    base = np.zeros(4)
    assert _quote_weight(actual, base, quotes, np.array([True, True, True, False])) == 0.8


def test_premarket_summary_excludes_the_first_regular_candle():
    ends = np.array([450, 465, 555, 570, 585]) * MINUTE_US
    values = np.array([[100, 101, 99, 100, 1000], [100, 102, 99, 101, 20], [101, 103, 101, 102, 30],
                       [102, 105, 102, 104, 50], [104, 155, 101, 150, 500]])
    features, last_end = _premarket_window(ends, values, cutoff=570 * MINUTE_US, previous_close=100)
    np.testing.assert_allclose(features, [400, 600, np.log1p(100), 3, 0])
    assert last_end == 570 * MINUTE_US
