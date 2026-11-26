"""Tests for last_window: test-window construction and the padding flag."""
import numpy as np
import pandas as pd

from cmapss_audit import last_window

FEATS = ["s1", "s2"]
LO, HI = np.zeros(2), np.ones(2)


def engine(n_cycles):
    """One test engine with n_cycles rows; sensor values equal the cycle index for easy checking."""
    c = np.arange(1, n_cycles + 1, dtype=float)
    return pd.DataFrame({"cycle": c, "s1": c, "s2": -c})


def test_long_engine_is_not_padded_and_keeps_last_rows():
    x, padded = last_window(engine(40), 30, FEATS, LO, HI)
    assert padded is False
    assert x.shape == (30, 2)
    np.testing.assert_allclose(x[:, 0], np.arange(11, 41))


def test_engine_exactly_window_length_is_not_padded():
    _, padded = last_window(engine(30), 30, FEATS, LO, HI)
    assert padded is False


def test_short_engine_is_padded_and_flag_is_set():
    x, padded = last_window(engine(20), 30, FEATS, LO, HI)
    assert padded is True
    assert x.shape == (30, 2)
    np.testing.assert_allclose(x[:10, 0], 1.0)              # front-padded with the first row
    np.testing.assert_allclose(x[10:, 0], np.arange(1, 21))  # original rows follow unchanged


def test_rows_are_sorted_by_cycle_before_windowing():
    x, _ = last_window(engine(40).iloc[::-1], 30, FEATS, LO, HI)
    np.testing.assert_allclose(x[:, 0], np.arange(11, 41))
