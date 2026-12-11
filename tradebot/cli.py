"""Command-line interface: `python -m tradebot <command> ...`."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from tradebot import data
from tradebot.backtest import BacktestConfig, Backtester
from tradebot.optimize import train_test, walk_forward
from tradebot.report import metrics_table, plot_equity
from tradebot.strategies import STRATEGIES, BuyAndHold, get_strategy


def _parse_params(pairs):
    params = {}
    for pair in pairs or []:
        key, _, raw = pair.partition("=")
        try:
            params[key] = json.loads(raw)
        except json.JSONDecodeError:
            params[key] = raw
    return params


def _config(args) -> BacktestConfig:
    return BacktestConfig(
        initial_cash=args.cash, commission_bps=args.commission_bps, slippage_bps=args.slippage_bps,
        stop_loss=args.stop_loss, target_vol=args.target_vol, max_leverage=args.max_leverage,
    )


def _add_common(p):
    p.add_argument("--data", default="SPY",
                   help="ticker (Yahoo Finance), path to a .csv, or 'synthetic[:seed]' (default: SPY)")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--short", action="store_true", help="allow short positions")
    p.add_argument("--cash", type=float, default=100_000)
    p.add_argument("--commission-bps", type=float, default=1.0)
    p.add_argument("--slippage-bps", type=float, default=2.0)
    p.add_argument("--stop-loss", type=float, default=None, help="e.g. 0.08 for an 8%% stop")
    p.add_argument("--target-vol", type=float, default=None, help="annualized vol target, e.g. 0.15")
    p.add_argument("--max-leverage", type=float, default=1.0)


def cmd_backtest(args):
    df = data.load(args.data, args.start, args.end)
    cfg = _config(args)
    strat = get_strategy(args.strategy, allow_short=args.short, **_parse_params(args.param))
    res = Backtester(strat, cfg).run(df)
    # Benchmark: plain buy & hold with the same costs, but no stop or vol targeting.
    bench_cfg = BacktestConfig(initial_cash=cfg.initial_cash, commission_bps=cfg.commission_bps,
                               slippage_bps=cfg.slippage_bps)
    bench = Backtester(BuyAndHold(), bench_cfg).run(df)
    print(f"\n{args.data}  {df.index[0].date()} -> {df.index[-1].date()}  ({len(df)} bars)\n")
    print(metrics_table({repr(strat): res.metrics, "Buy & hold": bench.metrics}))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.trades_frame().to_csv(out / "trades.csv", index=False)
    res.equity.to_csv(out / "equity.csv")
    chart = plot_equity({repr(strat): res.equity, "Buy & hold": bench.equity}, out / "equity.png",
                        title=f"{args.data}: {strat.name} vs buy & hold")
    print(f"\nSaved {out/'trades.csv'}, {out/'equity.csv'}, {chart}")


def cmd_compare(args):
    df = data.load(args.data, args.start, args.end)
    cfg = _config(args)
    results, curves = {}, {}
    for name in STRATEGIES:
        res = Backtester(get_strategy(name, allow_short=args.short), cfg).run(df)
        results[name] = res.metrics
        curves[name] = res.equity
    print(f"\n{args.data}  {df.index[0].date()} -> {df.index[-1].date()}\n")
    print(metrics_table(results))
    chart = plot_equity(curves, Path(args.out) / "compare.png", title=f"{args.data}: strategy comparison")
    print(f"\nSaved {chart}")


def cmd_optimize(args):
    df = data.load(args.data, args.start, args.end)
    cfg = _config(args)
    cls = STRATEGIES[args.strategy]
    if not cls.param_grid:
        raise SystemExit(f"{args.strategy} has no parameters to optimize")
    table, best, oos, split = train_test(df, cls, cfg, args.train_frac, args.metric, allow_short=args.short)
    cols = list(cls.param_grid) + ["sharpe", "cagr", "max_drawdown", "num_trades"]
    print(f"\nIn-sample grid search (before {split.date()}), top {args.top} by {args.metric}:\n")
    print(table[cols].head(args.top).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nBest params: {best}")
    print(f"Out-of-sample ({split.date()} -> {df.index[-1].date()}):\n")
    print(metrics_table({"in-sample best": table.iloc[0][list(oos)].to_dict(), "out-of-sample": oos}))
    if args.walk_forward:
        print(f"\nAnchored walk-forward ({args.walk_forward} folds):\n")
        wf = walk_forward(df, cls, cfg, args.walk_forward, args.metric, allow_short=args.short)
        print(wf.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def cmd_paper(args):
    from tradebot.broker import AlpacaPaperBroker, SimulatedBroker
    from tradebot.live import rebalance

    df = data.load(args.data, args.start, None)
    strat = get_strategy(args.strategy, allow_short=args.short, **_parse_params(args.param))
    broker = AlpacaPaperBroker() if args.broker == "alpaca" else SimulatedBroker(args.state, args.cash)
    symbol = args.symbol or args.data.upper()
    summary = rebalance(df, symbol, strat, broker, _config(args), dry_run=args.dry_run)
    print(json.dumps(summary, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tradebot", description="Backtest and paper-trade systematic strategies.")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)
    names = sorted(STRATEGIES)

    p = sub.add_parser("backtest", help="backtest one strategy against buy & hold")
    p.add_argument("strategy", choices=names)
    p.add_argument("--param", "-p", action="append", metavar="KEY=VALUE", help="strategy parameter")
    p.add_argument("--out", default="output")
    _add_common(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("compare", help="backtest every strategy with default params")
    p.add_argument("--out", default="output")
    _add_common(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("optimize", help="grid search in-sample, validate out-of-sample")
    p.add_argument("strategy", choices=[n for n in names if STRATEGIES[n].param_grid])
    p.add_argument("--metric", default="sharpe")
    p.add_argument("--train-frac", type=float, default=0.7)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--walk-forward", type=int, default=0, metavar="FOLDS")
    _add_common(p)
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("paper", help="compute today's signal and rebalance a paper account")
    p.add_argument("strategy", choices=names)
    p.add_argument("--param", "-p", action="append", metavar="KEY=VALUE")
    p.add_argument("--broker", choices=["sim", "alpaca"], default="sim")
    p.add_argument("--symbol", default=None, help="symbol to trade (defaults to --data)")
    p.add_argument("--state", default="paper_state.json", help="state file for the sim broker")
    p.add_argument("--dry-run", action="store_true", help="print the order without sending it")
    _add_common(p)
    p.set_defaults(func=cmd_paper)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)
    return 0
