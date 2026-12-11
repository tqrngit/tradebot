"""Performance and risk statistics."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 252


def drawdown(equity: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak (0 at highs, negative below)."""
    return equity / equity.cummax() - 1.0


def sharpe(returns: pd.Series, periods: int = PERIODS_PER_YEAR, rf: float = 0.0) -> float:
    excess = returns - rf / periods
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def sortino(returns: pd.Series, periods: int = PERIODS_PER_YEAR) -> float:
    downside = np.sqrt((returns.clip(upper=0) ** 2).mean())
    return float(returns.mean() / downside * np.sqrt(periods)) if downside > 0 else 0.0


def cagr(equity: pd.Series, periods: int = PERIODS_PER_YEAR) -> float:
    years = (len(equity) - 1) / periods
    if years <= 0 or equity.iloc[0] <= 0 or equity.iloc[-1] <= 0:
        return 0.0
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def compute_metrics(
    equity: pd.Series, trades: Iterable = (), exposure: Optional[pd.Series] = None
) -> dict:
    rets = equity.pct_change().dropna()
    dd = drawdown(equity)
    max_dd = float(dd.min())
    growth = cagr(equity)
    closed = [t for t in trades if getattr(t, "exit_reason", "") != "open"]
    pnls = np.array([t.pnl for t in closed])
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]

    return {
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": growth,
        "annual_vol": float(rets.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)) if len(rets) > 1 else 0.0,
        "sharpe": sharpe(rets) if len(rets) > 1 else 0.0,
        "sortino": sortino(rets) if len(rets) > 1 else 0.0,
        "max_drawdown": max_dd,
        "calmar": growth / abs(max_dd) if max_dd < 0 else 0.0,
        "num_trades": len(closed),
        "win_rate": float(len(wins) / len(pnls)) if len(pnls) else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) else float("inf") if len(wins) else 0.0,
        "avg_trade_return": float(np.mean([t.return_pct for t in closed])) if closed else 0.0,
        "exposure": float((exposure.abs() > 1e-9).mean()) if exposure is not None else float("nan"),
        "final_equity": float(equity.iloc[-1]),
    }


_FORMATS = {
    "total_return": "{:+.1%}",
    "cagr": "{:+.2%}",
    "annual_vol": "{:.1%}",
    "sharpe": "{:.2f}",
    "sortino": "{:.2f}",
    "max_drawdown": "{:.1%}",
    "calmar": "{:.2f}",
    "num_trades": "{:d}",
    "win_rate": "{:.0%}",
    "profit_factor": "{:.2f}",
    "avg_trade_return": "{:+.2%}",
    "exposure": "{:.0%}",
    "final_equity": "${:,.0f}",
}


def format_metrics(m: dict) -> dict:
    out = {}
    for k, v in m.items():
        fmt = _FORMATS.get(k, "{}")
        out[k] = fmt.format(int(v) if fmt.endswith("d}") else v)
    return out
