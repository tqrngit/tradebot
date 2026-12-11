"""Event-driven, bar-by-bar backtester for a single instrument.

Timing model (no look-ahead):
  * The strategy's signal for bar t is computed from data up to the close of t.
  * Orders are filled at the open of bar t+1, with slippage and commission.
  * Stop-losses are checked against each bar's high/low and fill at the stop
    price, or at the open if the bar gaps through it.
  * Equity is marked to market at each bar's close.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from tradebot import indicators as ind
from tradebot.metrics import compute_metrics
from tradebot.strategies import Strategy


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_bps: float = 1.0  # per side, in basis points of notional
    slippage_bps: float = 2.0  # adverse price move per fill, in basis points
    stop_loss: Optional[float] = None  # e.g. 0.08 = exit if price moves 8% against entry
    target_vol: Optional[float] = None  # e.g. 0.15 = scale exposure to 15% annualized vol
    vol_window: int = 20
    max_leverage: float = 1.0
    rebalance_threshold: float = 0.10  # skip resizes smaller than 10% of the current position


@dataclass
class Trade:
    direction: str
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp = None
    exit_price: float = float("nan")
    pnl: float = 0.0
    return_pct: float = 0.0
    bars_held: int = 0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    equity: pd.Series
    positions: pd.Series
    trades: List[Trade]
    fills: pd.DataFrame
    metrics: dict
    strategy: str
    config: BacktestConfig = field(repr=False, default=None)

    def trades_frame(self) -> pd.DataFrame:
        return pd.DataFrame([t.__dict__ for t in self.trades])


class Backtester:
    def __init__(self, strategy: Strategy, config: Optional[BacktestConfig] = None):
        self.strategy = strategy
        self.cfg = config or BacktestConfig()

    # ------------------------------------------------------------------ sizing
    def _target_exposure(self, df: pd.DataFrame) -> pd.Series:
        """Signal at close t, scaled by risk, to be executed at open t+1."""
        exposure = self.strategy.generate_signals(df)
        if self.cfg.target_vol:
            vol = ind.realized_vol(df["close"], self.cfg.vol_window)
            scale = (self.cfg.target_vol / vol).clip(upper=self.cfg.max_leverage)
            exposure = exposure * scale.fillna(0.0)
        else:
            exposure = exposure * self.cfg.max_leverage
        return exposure.clip(-self.cfg.max_leverage, self.cfg.max_leverage)

    # --------------------------------------------------------------------- run
    def run(self, df: pd.DataFrame) -> BacktestResult:
        cfg = self.cfg
        if len(df) < 2:
            raise ValueError("need at least two bars to backtest")
        target = self._target_exposure(df).to_numpy()
        o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        dates = df.index
        slip = cfg.slippage_bps / 1e4
        comm = cfg.commission_bps / 1e4

        cash = cfg.initial_cash
        shares = 0
        equity = np.empty(len(df))
        pos_hist = np.zeros(len(df))
        fills = []
        trades: List[Trade] = []
        open_trade: Optional[Trade] = None
        trade_cash = 0.0  # net cash flow of the open round trip
        trade_cost = 0.0  # gross notional of the entry fill
        entry_bar = 0
        stopped_side = 0  # side we were stopped out of; blocks re-entry until the signal changes

        def fill(i: int, qty: int, raw_price: float, reason: str) -> None:
            nonlocal cash, shares, open_trade, trade_cash, trade_cost, entry_bar
            if qty == 0:
                return
            price = raw_price * (1 + slip) if qty > 0 else raw_price * (1 - slip)
            fee = abs(qty) * price * comm
            cash -= qty * price + fee
            old = shares
            shares += qty
            fills.append(dict(date=dates[i], qty=qty, price=price, fee=fee, reason=reason))

            # Close the open round trip if flat or flipped.
            if open_trade is not None and (shares == 0 or np.sign(shares) != np.sign(old)):
                closing_qty = -old
                closing_flow = -(closing_qty * price) - abs(closing_qty) * price * comm
                pnl = trade_cash + closing_flow
                open_trade.exit_date = dates[i]
                open_trade.exit_price = price
                open_trade.pnl = pnl
                open_trade.return_pct = pnl / trade_cost if trade_cost else 0.0
                open_trade.bars_held = i - entry_bar
                open_trade.exit_reason = reason
                trades.append(open_trade)
                open_trade = None
                qty, old = shares, 0  # any remainder opens a new trade below
                fee = abs(qty) * price * comm
            if open_trade is None and shares != 0:
                open_trade = Trade("long" if shares > 0 else "short", dates[i], price)
                trade_cash = -(qty * price) - fee
                trade_cost = abs(qty) * price
                entry_bar = i
            elif open_trade is not None:
                trade_cash += -(qty * price) - fee

        for i in range(len(df)):
            # 1) Execute yesterday's target at today's open.
            if i > 0:
                tgt = target[i - 1]
                side = int(np.sign(tgt))
                if stopped_side and side != stopped_side:
                    stopped_side = 0
                if stopped_side:
                    tgt = 0.0
                equity_open = cash + shares * o[i]
                want = int(math.floor(abs(equity_open * tgt) / (o[i] * (1 + slip)))) * int(np.sign(tgt))
                delta = want - shares
                resize_only = shares != 0 and want != 0 and np.sign(want) == np.sign(shares)
                if resize_only and abs(delta) < cfg.rebalance_threshold * abs(shares):
                    delta = 0
                fill(i, delta, o[i], "signal")

            # 2) Intrabar stop-loss.
            if cfg.stop_loss and open_trade is not None and shares != 0:
                entry = open_trade.entry_price
                if shares > 0:
                    stop_px = entry * (1 - cfg.stop_loss)
                    if l[i] <= stop_px:
                        fill(i, -shares, min(o[i], stop_px), "stop")
                        stopped_side = 1
                else:
                    stop_px = entry * (1 + cfg.stop_loss)
                    if h[i] >= stop_px:
                        fill(i, -shares, max(o[i], stop_px), "stop")
                        stopped_side = -1

            # 3) Mark to market.
            equity[i] = cash + shares * c[i]
            pos_hist[i] = shares * c[i] / equity[i] if equity[i] else 0.0

        if open_trade is not None:  # report the open position marked at the last close
            mtm = trade_cash + shares * c[-1]
            open_trade.exit_price = c[-1]
            open_trade.pnl = mtm
            open_trade.return_pct = mtm / trade_cost if trade_cost else 0.0
            open_trade.bars_held = len(df) - 1 - entry_bar
            open_trade.exit_reason = "open"
            trades.append(open_trade)

        equity_s = pd.Series(equity, index=dates, name="equity")
        positions = pd.Series(pos_hist, index=dates, name="exposure")
        fills_df = pd.DataFrame(fills, columns=["date", "qty", "price", "fee", "reason"])
        metrics = compute_metrics(equity_s, trades, positions)
        return BacktestResult(equity_s, positions, trades, fills_df, metrics, repr(self.strategy), cfg)


def run_backtest(df: pd.DataFrame, strategy: Strategy, **config) -> BacktestResult:
    return Backtester(strategy, BacktestConfig(**config)).run(df)
