"""Market data loading: Yahoo Finance (cached), CSV files, or synthetic prices."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]
DEFAULT_CACHE = Path("data")


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case columns, keep OHLCV, sort by date, drop bad rows."""
    if isinstance(df.columns, pd.MultiIndex):  # yfinance >= 0.2.48 returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=lambda c: str(c).strip().lower())
    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise ValueError(f"price data is missing columns: {missing}")
    df = df[OHLCV].astype(float)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df[~df.index.duplicated()].sort_index()
    return df.dropna(subset=["open", "high", "low", "close"])


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with a date column (or index) and OHLCV columns."""
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in ("date", "datetime", "timestamp")), None)
    if date_col is None:
        raise ValueError("CSV needs a date/datetime/timestamp column")
    return _normalize(df.set_index(date_col))


def fetch_yahoo(
    symbol: str,
    start: str = "2015-01-01",
    end: Optional[str] = None,
    cache_dir: Path = DEFAULT_CACHE,
    refresh: bool = False,
) -> pd.DataFrame:
    """Download split/dividend-adjusted daily bars from Yahoo Finance, cached as CSV."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{symbol.upper()}_{start}_{end or 'latest'}.csv"
    if cache.exists() and not refresh and end is not None:
        return load_csv(cache)

    import yfinance as yf  # imported lazily so tests run offline

    raw = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"no data returned for {symbol!r}")
    df = _normalize(raw)
    df.to_csv(cache)
    return df


def synthetic_prices(
    n_bars: int = 2520,
    seed: int = 42,
    start_price: float = 100.0,
    start_date: str = "2015-01-02",
) -> pd.DataFrame:
    """Regime-switching geometric Brownian motion with realistic OHLC bars.

    Alternates between trending and choppy regimes so that both trend-following
    and mean-reversion strategies have something to find. Deterministic per seed.
    """
    rng = np.random.default_rng(seed)
    regimes = [(0.0006, 0.010), (-0.0004, 0.018), (0.0000, 0.008)]  # (daily drift, daily vol)
    drift = np.empty(n_bars)
    vol = np.empty(n_bars)
    i = 0
    while i < n_bars:
        mu, sigma = regimes[rng.integers(len(regimes))]
        length = int(rng.integers(60, 250))
        drift[i : i + length] = mu
        vol[i : i + length] = sigma
        i += length

    rets = drift + vol * rng.standard_normal(n_bars)
    close = start_price * np.exp(np.cumsum(rets))
    prev_close = np.concatenate([[start_price], close[:-1]])
    gap = vol * 0.3 * rng.standard_normal(n_bars)
    open_ = prev_close * np.exp(gap)
    wick = np.abs(rng.standard_normal((2, n_bars))) * vol * 0.5
    high = np.maximum(open_, close) * np.exp(wick[0])
    low = np.minimum(open_, close) * np.exp(-wick[1])
    volume = rng.integers(500_000, 5_000_000, n_bars).astype(float)

    index = pd.bdate_range(start_date, periods=n_bars, name="date")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index
    )


def load(source: str, start: str = "2015-01-01", end: Optional[str] = None) -> pd.DataFrame:
    """Resolve a data source string: 'synthetic', 'synthetic:<seed>', a .csv path, or a ticker."""
    if source.startswith("synthetic"):
        seed = int(source.split(":", 1)[1]) if ":" in source else 42
        return synthetic_prices(seed=seed)
    if source.lower().endswith(".csv"):
        return load_csv(source)
    return fetch_yahoo(source, start=start, end=end)
