# tradebot

An event-driven backtesting and paper-trading framework for systematic equity strategies, written in Python.

It runs the **same strategy code** in historical backtests and in a daily paper-trading loop, models realistic execution (next-bar fills, slippage, commissions, gap-aware stop-losses), and checks parameter choices **out of sample** with walk-forward validation, so the numbers don't come from curve-fitting.

![SMA crossover with volatility targeting vs. buy & hold on SPY](docs/sma_vol_target_spy.png)

## Results (SPY, 2010–2025, 1 bp commission + 2 bp slippage per side)

| | SMA crossover + 12% vol target + 10% stop | Buy & hold SPY |
|---|---:|---:|
| CAGR | 8.6% | 14.0% |
| Volatility | 10.0% | 17.2% |
| Sharpe | **0.87** | 0.85 |
| Max drawdown | **−14.6%** | −33.7% |
| Calmar | **0.59** | 0.41 |

These are honest numbers: the risk-managed strategy **does not beat buy & hold on raw return** in a strong bull market. What it does is deliver similar risk-adjusted return (Sharpe) with **less than half the drawdown**. That was the design goal, and it's the trade-off most real trend-following systems make.

Walk-forward validation (anchored, 3 folds, parameters re-fit before each fold) gave out-of-sample Sharpe ratios of 0.76, 0.62 and 0.75. The edge holds up on data the optimizer never saw.

## Features

- **Backtesting engine** (`tradebot/backtest.py`): runs bar by bar with no look-ahead. Signals are computed at the close of bar *t* and filled at the open of *t+1*. It supports long and short positions, slippage and commissions, intrabar stop-losses that fill at the open when price gaps through the stop, volatility-targeted position sizing, and a rebalance threshold to avoid churn.
- **Strategies** (`tradebot/strategies.py`): SMA crossover (trend), RSI mean reversion, Bollinger breakout, time-series momentum, and a buy-and-hold benchmark. New strategies subclass `Strategy` and implement one method.
- **Metrics** (`tradebot/metrics.py`): CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, win rate, profit factor, and time in market.
- **Optimization** (`tradebot/optimize.py`): grid search on a training window, evaluation on a held-out test window, and anchored walk-forward analysis.
- **Paper trading** (`tradebot/live.py`, `tradebot/broker.py`): a local simulated broker with persistent JSON state, plus an [Alpaca](https://alpaca.markets) paper-trading adapter. The Alpaca base URL is hard-coded to the paper endpoint, so the bot cannot trade real money.
- **Data**: adjusted daily bars from Yahoo Finance (cached), any OHLCV CSV, or a deterministic regime-switching synthetic market for offline tests.
- **Tests**: 31 pytest tests, including property tests showing that indicators and signals never use future data, and that per-trade P&L reconciles exactly with the equity curve.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

```bash
# Compare every strategy on SPY
python -m tradebot compare --data SPY --start 2010-01-01

# One strategy with risk management; writes trades.csv, equity.csv, equity.png to output/
python -m tradebot backtest sma --data SPY --target-vol 0.12 --stop-loss 0.10 -p fast=30 -p slow=150

# Grid search in-sample, validate out-of-sample, plus 3-fold walk-forward
python -m tradebot optimize sma --data SPY --walk-forward 3

# Paper trade: compute today's signal and rebalance a simulated account (run daily from cron)
python -m tradebot paper sma --data SPY --target-vol 0.12

# ...or against an Alpaca paper account
export ALPACA_API_KEY_ID=... ALPACA_API_SECRET_KEY=...
python -m tradebot paper sma --data SPY --broker alpaca --dry-run
```

Use `--data synthetic` to run anything offline, and `--short` to allow short positions.

## Project layout

```
tradebot/
  backtest.py    event-driven engine, fills, stops, sizing, trade ledger
  strategies.py  Strategy base class and implementations
  indicators.py  SMA, EMA, RSI, Bollinger Bands, ATR, realized volatility
  metrics.py     performance and risk statistics
  optimize.py    grid search, train/test split, walk-forward
  broker.py      simulated broker + Alpaca paper adapter
  live.py        daily rebalance loop shared with the backtester's sizing
  data.py        Yahoo Finance / CSV / synthetic data
  report.py      tables and charts
  cli.py         command-line interface
tests/           pytest suite
```

## Design notes

- **No look-ahead, enforced by tests.** The tests change prices after bar *N* and assert that no indicator or signal before *N* changes.
- **One sizing model.** The live rebalancer uses the same volatility-targeting and threshold logic as the backtester, so paper results should track backtests.
- **Exact accounting.** Every fill updates cash, and every round trip's P&L includes its own fees and slippage. The sum of trade P&L equals the final equity change to the cent.

## Limitations

Single-instrument, daily bars, no borrow costs for shorts, and Yahoo data has survivorship and adjustment quirks. This is a research and learning project, not investment advice.
