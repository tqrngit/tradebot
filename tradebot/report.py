"""Text tables and charts for backtest results."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from tradebot.metrics import drawdown, format_metrics

LABELS = {
    "total_return": "Total return", "cagr": "CAGR", "annual_vol": "Volatility",
    "sharpe": "Sharpe", "sortino": "Sortino", "max_drawdown": "Max drawdown",
    "calmar": "Calmar", "num_trades": "Trades", "win_rate": "Win rate",
    "profit_factor": "Profit factor", "avg_trade_return": "Avg trade",
    "exposure": "Time in market", "final_equity": "Final equity",
}


def metrics_table(results: Dict[str, dict]) -> str:
    """Side-by-side table of formatted metrics, one column per run."""
    frame = pd.DataFrame({name: format_metrics(m) for name, m in results.items()})
    frame.index = [LABELS.get(k, k) for k in frame.index]
    return frame.to_string()


def plot_equity(curves: Dict[str, pd.Series], path: str | Path, title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for name, eq in curves.items():
        ax1.plot(eq.index, eq / eq.iloc[0], label=name, linewidth=1.4)
        ax2.plot(eq.index, drawdown(eq) * 100, linewidth=1.0)
    ax1.set_ylabel("Growth of \\$1")
    ax1.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator

    ax1.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5, 7)))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}x"))
    ax1.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(alpha=0.3)
    ax1.set_title(title)
    ax2.set_ylabel("Drawdown %")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
