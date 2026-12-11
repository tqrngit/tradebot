import pandas as pd
import pytest

from tradebot.strategies import STRATEGIES, get_strategy


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_signals_shape_and_range(prices, name):
    sig = get_strategy(name).generate_signals(prices)
    assert sig.index.equals(prices.index)
    assert sig.between(0, 1).all(), "long-only by default"
    sig_short = get_strategy(name, allow_short=True).generate_signals(prices)
    assert sig_short.between(-1, 1).all()


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_signals_do_not_look_ahead(prices, name):
    cut = 900
    altered = prices.copy()
    altered.iloc[cut:, :4] *= 0.5
    strat = get_strategy(name, allow_short=True)
    pd.testing.assert_series_equal(
        strat.generate_signals(prices).iloc[:cut], strat.generate_signals(altered).iloc[:cut]
    )


def test_unknown_strategy():
    with pytest.raises(ValueError):
        get_strategy("nope")


def test_sma_crossover_goes_long_in_uptrend():
    idx = pd.bdate_range("2020-01-01", periods=300)
    close = pd.Series(range(100, 400), index=idx, dtype=float)
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0})
    sig = get_strategy("sma", fast=10, slow=50).generate_signals(df)
    assert (sig.iloc[60:] == 1).all()
