import numpy as np
import pandas as pd
import pytest

from tradebot.backtest import BacktestConfig, Backtester, run_backtest
from tradebot.strategies import BuyAndHold, Strategy


class Fixed(Strategy):
    """Test helper: replay a given exposure series."""

    name = "fixed"

    def __init__(self, sig, **kw):
        super().__init__(allow_short=True, **kw)
        self.sig = sig

    def _raw_signals(self, df):
        return self.sig


def make_df(closes, opens=None):
    idx = pd.bdate_range("2021-01-01", periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    o = pd.Series(opens if opens is not None else closes, index=idx, dtype=float)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1.0})


def test_flat_strategy_keeps_cash(prices):
    res = run_backtest(prices, Fixed(pd.Series(0.0, index=prices.index)))
    assert res.equity.eq(100_000).all()
    assert res.trades == []


def test_buy_and_hold_tracks_price_without_costs(prices):
    res = run_backtest(prices, BuyAndHold(), commission_bps=0, slippage_bps=0, initial_cash=1e9)
    # Enters at bar 1's open, then follows the close.
    expected = prices["close"].iloc[-1] / prices["open"].iloc[1]
    assert res.equity.iloc[-1] / 1e9 == pytest.approx(expected, rel=1e-4)


def test_fills_at_next_open_not_same_close():
    df = make_df(closes=[100, 100, 120, 120], opens=[100, 110, 110, 120])
    sig = pd.Series([1.0, 0.0, 0.0, 0.0], index=df.index)  # signal on bar 0 -> buy bar 1 open, sell bar 2 open
    res = run_backtest(df, Fixed(sig), commission_bps=0, slippage_bps=0, initial_cash=1100)
    assert list(res.fills["price"]) == [110, 110]
    assert res.trades[0].pnl == pytest.approx(0.0)


def test_costs_reduce_pnl():
    df = make_df([100, 100, 110, 110])
    sig = pd.Series([1.0, 0.0, 0.0, 0.0], index=df.index)
    free = run_backtest(df, Fixed(sig), commission_bps=0, slippage_bps=0)
    paid = run_backtest(df, Fixed(sig), commission_bps=10, slippage_bps=10)
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]
    assert paid.trades[0].pnl == pytest.approx(paid.equity.iloc[-1] - 100_000)


def test_short_profits_when_price_falls():
    df = make_df([100, 100, 90, 80, 80])
    sig = pd.Series([-1.0, -1.0, -1.0, 0.0, 0.0], index=df.index)
    res = run_backtest(df, Fixed(sig), commission_bps=0, slippage_bps=0)
    assert res.trades[0].direction == "short"
    assert res.trades[0].pnl > 0
    assert res.equity.iloc[-1] == pytest.approx(100_000 + res.trades[0].pnl)


def test_flip_long_to_short_records_two_trades():
    df = make_df([100, 100, 110, 100, 100])
    sig = pd.Series([1.0, -1.0, -1.0, 0.0, 0.0], index=df.index)
    res = run_backtest(df, Fixed(sig), commission_bps=0, slippage_bps=0)
    assert [t.direction for t in res.trades] == ["long", "short"]
    assert sum(t.pnl for t in res.trades) == pytest.approx(res.equity.iloc[-1] - 100_000)


def test_stop_loss_caps_loss_and_blocks_reentry():
    closes = [100, 100, 100, 85, 80, 80]
    opens = [100, 100, 100, 99, 80, 80]
    df = make_df(closes, opens)
    df.loc[df.index[3], "low"] = 84
    sig = pd.Series(1.0, index=df.index)
    res = run_backtest(df, Fixed(sig), commission_bps=0, slippage_bps=0, stop_loss=0.10)
    first = res.trades[0]
    assert first.exit_reason == "stop"
    assert first.exit_price == pytest.approx(90.0)
    assert len(res.trades) == 1  # no re-entry while the signal stays long
    assert res.positions.iloc[-1] == 0


def test_trade_pnl_reconciles_with_equity(prices):
    from tradebot.strategies import get_strategy

    res = run_backtest(prices, get_strategy("rsi", allow_short=True), stop_loss=0.07)
    total = sum(t.pnl for t in res.trades)
    assert total == pytest.approx(res.equity.iloc[-1] - 100_000, rel=1e-9, abs=1e-6)


def test_vol_targeting_limits_exposure(prices):
    res = run_backtest(prices, BuyAndHold(), target_vol=0.05, max_leverage=1.0)
    assert res.positions.abs().max() <= 1.0 + 1e-6
    assert res.metrics["annual_vol"] < run_backtest(prices, BuyAndHold()).metrics["annual_vol"]


def test_never_negative_cash_when_long_only(prices):
    res = Backtester(BuyAndHold(), BacktestConfig()).run(prices)
    assert (res.positions <= 1.0 + 1e-9).all()
