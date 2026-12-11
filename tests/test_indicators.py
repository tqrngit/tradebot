import numpy as np
import pandas as pd

from tradebot import indicators as ind


def test_sma_matches_manual():
    s = pd.Series([1.0, 2, 3, 4, 5])
    out = ind.sma(s, 3)
    assert out.isna().sum() == 2
    assert out.iloc[-1] == 4.0


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert ind.rsi(up, 14).dropna().eq(100).all()
    down = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert ind.rsi(down, 14).dropna().lt(1e-9).all()


def test_rsi_within_range(prices):
    r = ind.rsi(prices["close"]).dropna()
    assert r.between(0, 100).all()


def test_bollinger_ordering(prices):
    mid, upper, lower = ind.bollinger(prices["close"], 20, 2)
    valid = mid.notna()
    assert (upper[valid] >= mid[valid]).all() and (mid[valid] >= lower[valid]).all()


def test_indicators_do_not_look_ahead(prices):
    """Changing a future price must not change any earlier indicator value."""
    cut = 800
    altered = prices.copy()
    altered.iloc[cut:, :4] *= 1.5
    for fn in (lambda d: ind.sma(d["close"], 50), lambda d: ind.rsi(d["close"]), ind.atr):
        a, b = fn(prices).iloc[:cut], fn(altered).iloc[:cut]
        pd.testing.assert_series_equal(a, b)
