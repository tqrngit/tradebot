"""Vectorized technical indicators. Every value at row t uses data up to and including t."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index, 0-100."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    # No losses in the window means maximum strength.
    out = out.where(avg_loss != 0, 100.0)
    return out.where(avg_gain.notna())


def bollinger(close: pd.Series, window: int = 20, k: float = 2.0):
    """Return (middle, upper, lower) Bollinger Bands."""
    mid = sma(close, window)
    std = close.rolling(window, min_periods=window).std(ddof=0)
    return mid, mid + k * std, mid - k * std


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average True Range (Wilder smoothing)."""
    prev_close = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def realized_vol(close: pd.Series, window: int = 20, periods_per_year: int = 252) -> pd.Series:
    """Annualized rolling volatility of log returns."""
    log_ret = np.log(close).diff()
    return log_ret.rolling(window, min_periods=window).std() * np.sqrt(periods_per_year)
