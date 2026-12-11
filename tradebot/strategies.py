"""Trading strategies.

A strategy turns a price DataFrame into a target-exposure Series in [-1, 1]
(1 = fully long, 0 = flat, -1 = fully short). The value at bar t may only use
information available at the close of bar t; the backtester executes it at the
next bar's open, so there is no look-ahead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Type

import numpy as np
import pandas as pd

from tradebot import indicators as ind


class Strategy(ABC):
    name: str = "base"
    #: Parameter grid used by `tradebot optimize`.
    param_grid: Dict[str, list] = {}

    def __init__(self, allow_short: bool = False, **params):
        self.allow_short = allow_short
        self.params = {**self.defaults(), **params}

    @classmethod
    def defaults(cls) -> dict:
        return {k: v[len(v) // 2] for k, v in cls.param_grid.items()}

    @abstractmethod
    def _raw_signals(self, df: pd.DataFrame) -> pd.Series:
        """Return exposure in [-1, 1]; NaN where the indicator is still warming up."""

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        sig = self._raw_signals(df).astype(float)
        if not self.allow_short:
            sig = sig.clip(lower=0)
        return sig.clip(-1, 1).fillna(0.0).rename("signal")

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{type(self).__name__}({args})"


class SmaCrossover(Strategy):
    """Trend following: long when the fast moving average is above the slow one."""

    name = "sma"
    param_grid = {"fast": [10, 20, 30, 50], "slow": [100, 150, 200]}

    def _raw_signals(self, df):
        fast = ind.sma(df["close"], self.params["fast"])
        slow = ind.sma(df["close"], self.params["slow"])
        sig = pd.Series(np.where(fast > slow, 1.0, -1.0), index=df.index)
        return sig.where(slow.notna())


class RsiMeanReversion(Strategy):
    """Mean reversion: buy oversold, exit when RSI recovers. Holds state between bars."""

    name = "rsi"
    param_grid = {"window": [7, 14, 21], "oversold": [25, 30, 35], "exit": [50, 55, 60]}

    def _raw_signals(self, df):
        r = ind.rsi(df["close"], self.params["window"])
        lo, ex = self.params["oversold"], self.params["exit"]
        hi, short_exit = 100 - lo, 100 - ex
        pos = 0.0
        out = np.full(len(df), np.nan)
        for i, val in enumerate(r.to_numpy()):
            if np.isnan(val):
                continue
            if pos == 0:
                if val < lo:
                    pos = 1.0
                elif val > hi and self.allow_short:
                    pos = -1.0
            elif pos > 0 and val > ex:
                pos = 0.0
            elif pos < 0 and val < short_exit:
                pos = 0.0
            out[i] = pos
        return pd.Series(out, index=df.index)


class BollingerBreakout(Strategy):
    """Volatility breakout: enter on a close above the upper band, exit below the middle."""

    name = "bollinger"
    param_grid = {"window": [10, 20, 30], "k": [1.5, 2.0, 2.5]}

    def _raw_signals(self, df):
        mid, upper, lower = ind.bollinger(df["close"], self.params["window"], self.params["k"])
        close = df["close"].to_numpy()
        pos = 0.0
        out = np.full(len(df), np.nan)
        for i in range(len(df)):
            if np.isnan(mid.iat[i]):
                continue
            if pos == 0:
                if close[i] > upper.iat[i]:
                    pos = 1.0
                elif close[i] < lower.iat[i] and self.allow_short:
                    pos = -1.0
            elif pos > 0 and close[i] < mid.iat[i]:
                pos = 0.0
            elif pos < 0 and close[i] > mid.iat[i]:
                pos = 0.0
            out[i] = pos
        return pd.Series(out, index=df.index)


class Momentum(Strategy):
    """Time-series momentum: long when the trailing N-day return exceeds a threshold."""

    name = "momentum"
    param_grid = {"lookback": [60, 126, 252], "threshold": [0.0, 0.02, 0.05]}

    def _raw_signals(self, df):
        ret = df["close"].pct_change(self.params["lookback"])
        th = self.params["threshold"]
        sig = pd.Series(np.select([ret > th, ret < -th], [1.0, -1.0], 0.0), index=df.index)
        return sig.where(ret.notna())


class BuyAndHold(Strategy):
    """Benchmark: always fully long."""

    name = "buyhold"

    def _raw_signals(self, df):
        return pd.Series(1.0, index=df.index)


STRATEGIES: Dict[str, Type[Strategy]] = {
    cls.name: cls for cls in (SmaCrossover, RsiMeanReversion, BollingerBreakout, Momentum, BuyAndHold)
}


def get_strategy(name: str, **params) -> Strategy:
    try:
        return STRATEGIES[name](**params)
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; choose from {sorted(STRATEGIES)}") from None
