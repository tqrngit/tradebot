import pandas as pd
import pytest

from tradebot.cli import main
from tradebot.metrics import compute_metrics, drawdown


def test_drawdown_and_metrics():
    eq = pd.Series([100, 120, 90, 130], index=pd.bdate_range("2020-01-01", periods=4), dtype=float)
    assert drawdown(eq).min() == pytest.approx(-0.25)
    m = compute_metrics(eq)
    assert m["total_return"] == pytest.approx(0.30)
    assert m["max_drawdown"] == pytest.approx(-0.25)


def test_cli_backtest_and_compare(tmp_path, capsys):
    assert main(["backtest", "sma", "--data", "synthetic:3", "-p", "fast=20", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "equity.png").exists() and (tmp_path / "trades.csv").exists()
    assert main(["compare", "--data", "synthetic:3", "--out", str(tmp_path)]) == 0
    assert "Sharpe" in capsys.readouterr().out


def test_cli_optimize(capsys):
    assert main(["optimize", "momentum", "--data", "synthetic:5", "--walk-forward", "2"]) == 0
    assert "Out-of-sample" in capsys.readouterr().out


def test_cli_paper_sim_round_trip(tmp_path, capsys):
    state = tmp_path / "state.json"
    args = ["paper", "buyhold", "--data", "synthetic", "--symbol", "TEST", "--state", str(state)]
    assert main(args) == 0
    assert state.exists()
    assert main(args) == 0  # second run: already at target, no new order
    out = capsys.readouterr().out
    assert '"order_qty": 0' in out
