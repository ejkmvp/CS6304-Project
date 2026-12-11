import numpy as np
import pytest

from kronos_poc.content_study import _pool_features
from kronos_poc.events import PATTERNS, event_flags
from kronos_poc.lexical import pool_words
from kronos_poc.novelty import _novelty_features
from kronos_poc.stance import trading_stance


def test_event_mentions_keep_positive_and_negative_catalysts_distinct():
    positive = dict(zip(PATTERNS, event_flags("Beats revenue estimates, raises guidance and gets upgraded")))
    negative = dict(zip(PATTERNS, event_flags("Missed EPS expectations, cut guidance and was downgraded")))
    assert positive["earnings_beat"] and positive["guidance_raise"] and positive["analyst_upgrade"]
    assert negative["earnings_miss"] and negative["guidance_cut"] and negative["analyst_downgrade"]
    assert not any(positive[name] for name in ("earnings_miss", "guidance_cut", "analyst_downgrade"))
    assert not any(event_flags("Just checking in. See you tomorrow!"))


def test_text_pooling_uses_recipient_counts_and_excludes_empty_bins():
    values = np.array([[1.0], [8.0], [20.0]])
    borrowed_slots = np.array([[1, 0, 2]])
    recipient_counts = np.array([[2, 1, 0]])
    windows = [np.array([[True, True, True]]), np.array([[False, False, True]])]
    np.testing.assert_allclose(_pool_features(values, borrowed_slots, recipient_counts, windows), [[17 / 3, 0]])


def test_sparse_word_pooling_preserves_causal_window_weights():
    pytest.importorskip("sklearn")
    from scipy.sparse import csr_matrix

    values = csr_matrix([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    slots = np.array([[0, 1, 2], [2, 1, 0]])
    counts = np.array([[2, 1, 99], [0, 0, 0]])
    recent = np.array([[True, True, False], [True, True, True]])
    expected = np.array([[2, 1], [0, 0]]) / np.sqrt(5)
    np.testing.assert_allclose(pool_words(values, slots, counts, recent).toarray(), expected, rtol=1e-7)


def test_discussion_novelty_counts_each_distinct_earlier_bin_once():
    sparse = pytest.importorskip("scipy.sparse")
    mix = 1 / np.sqrt(2)
    words = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0], [mix, mix]])
    events = np.array([[2.0], [4.0], [6.0]])
    matches = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1]])
    features = _novelty_features(words, events, matches)
    np.testing.assert_allclose(features, [[0, 0, 0, 0], [1, 1, 2, 1], [1 - mix, 1 - mix, 3, 2]])


@pytest.mark.parametrize(("text", "ticker", "expected"), [
    ("Still bullish $TSLA and buying here", "TSLA", 1),
    ("Going short $GOOGL", "GOOG", -1),
    ("I am not bearish on $TSLA", "TSLA", 0),
    ("Bullish $TSLA and bearish $AAPL", "TSLA", 0),
    ("$TSLA is sometimes bullish and sometimes bearish", "TSLA", 0),
    ("$TSLA shares are up 2% today", "TSLA", 0),
])
def test_explicit_stance_requires_a_target_and_unambiguous_direction(text, ticker, expected):
    assert trading_stance(text, ticker, {"GOOGL": "GOOG"}) == expected
