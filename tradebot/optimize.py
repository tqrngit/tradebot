"""Parameter search with out-of-sample validation.

Grid-searching on the full history overfits. This module searches on a training
window and reports how the chosen parameters do on data they never saw, both as
a single train/test split and as rolling walk-forward folds.
"""

from __future__ import annotations

import itertools
from typing import List, Type

import pandas as pd

from tradebot.backtest import BacktestConfig, Backtester
from tradebot.metrics import compute_metrics
from tradebot.strategies import Strategy


def grid(strategy_cls: Type[Strategy]) -> List[dict]:
    keys = list(strategy_cls.param_grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*strategy_cls.param_grid.values())]
    # Skip nonsensical combos such as fast >= slow.
    return [p for p in combos if not ("fast" in p and "slow" in p and p["fast"] >= p["slow"])]


def search(df, strategy_cls, config: BacktestConfig, metric: str = "sharpe", **strategy_kw) -> pd.DataFrame:
    rows = []
    for params in grid(strategy_cls):
        res = Backtester(strategy_cls(**params, **strategy_kw), config).run(df)
        rows.append({**params, **res.metrics})
    return pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)


def train_test(df, strategy_cls, config, train_frac=0.7, metric="sharpe", **strategy_kw):
    """Fit on the first `train_frac` of bars, evaluate the best params on the rest."""
    split = int(len(df) * train_frac)
    table = search(df.iloc[:split], strategy_cls, config, metric, **strategy_kw)
    best = {k: table.iloc[0][k] for k in strategy_cls.param_grid}
    best = {k: type(strategy_cls.param_grid[k][0])(v) for k, v in best.items()}
    # Warm indicators up on training bars so the test window starts with live signals,
    # then score only the bars after the split.
    warmup = max([v for v in best.values() if isinstance(v, int)] + [config.vol_window]) + 1
    start = max(split - warmup, 0)
    test = Backtester(strategy_cls(**best, **strategy_kw), config).run(df.iloc[start:])
    offset = split - start
    test_eq = test.equity.iloc[offset:]
    test_metrics = compute_metrics(
        test_eq,
        [t for t in test.trades if t.entry_date >= test_eq.index[0]],
        test.positions.iloc[offset:],
    )
    return table, best, test_metrics, df.index[split]


def walk_forward(df, strategy_cls, config, n_folds=4, metric="sharpe", **strategy_kw) -> pd.DataFrame:
    """Anchored walk-forward: train on everything before each fold, test on the fold."""
    fold = len(df) // (n_folds + 1)
    rows = []
    for k in range(1, n_folds + 1):
        window = df.iloc[: fold * (k + 1)]
        _, best, oos, split_date = train_test(
            window, strategy_cls, config, train_frac=k / (k + 1), metric=metric, **strategy_kw
        )
        rows.append({"test_start": split_date.date(), "test_end": window.index[-1].date(),
                     **best, **{f"oos_{m}": oos[m] for m in ("sharpe", "total_return", "max_drawdown")}})
    return pd.DataFrame(rows)
