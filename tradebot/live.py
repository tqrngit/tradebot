"""Paper trading: run the same strategy code used in backtests against a broker.

Designed to be run once per day after the close (e.g. from cron). It computes the
latest signal and rebalances so the position matches the backtester's sizing.
"""

from __future__ import annotations

import logging
import math

import pandas as pd

from tradebot import indicators as ind
from tradebot.backtest import BacktestConfig
from tradebot.broker import Broker
from tradebot.strategies import Strategy

log = logging.getLogger("tradebot.live")


def target_shares(df: pd.DataFrame, strategy: Strategy, cfg: BacktestConfig, equity: float) -> int:
    signal = strategy.generate_signals(df).iloc[-1]
    if cfg.target_vol:
        vol = ind.realized_vol(df["close"], cfg.vol_window).iloc[-1]
        scale = min(cfg.max_leverage, cfg.target_vol / vol) if vol and not math.isnan(vol) else 0.0
    else:
        scale = cfg.max_leverage
    exposure = max(-cfg.max_leverage, min(cfg.max_leverage, signal * scale))
    price = df["close"].iloc[-1]
    return int(math.floor(abs(equity * exposure) / price)) * (1 if exposure >= 0 else -1)


def rebalance(df: pd.DataFrame, symbol: str, strategy: Strategy, broker: Broker,
              cfg: BacktestConfig, dry_run: bool = False) -> dict:
    price = float(df["close"].iloc[-1])
    current = broker.position(symbol)
    equity = broker.equity(symbol, price)
    want = target_shares(df, strategy, cfg, equity)
    delta = want - current
    if current and want and (want > 0) == (current > 0) and abs(delta) < cfg.rebalance_threshold * abs(current):
        delta = 0
    summary = {"date": str(df.index[-1].date()), "symbol": symbol, "price": round(price, 2),
               "equity": round(equity, 2), "position": current, "target": want, "order_qty": delta}
    if delta and not dry_run:
        summary["order"] = broker.submit_market_order(symbol, delta, price)
    log.info("rebalance %s", summary)
    return summary
