"""Brokers for paper trading.

`SimulatedBroker` keeps a local paper account in a JSON file.
`AlpacaPaperBroker` talks to Alpaca's *paper* trading API only: the base URL is
fixed to the paper endpoint so this code cannot place real-money orders.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path


class Broker(ABC):
    @abstractmethod
    def equity(self, symbol: str, price: float) -> float: ...

    @abstractmethod
    def position(self, symbol: str) -> int: ...

    @abstractmethod
    def submit_market_order(self, symbol: str, qty: int, price_hint: float) -> dict:
        """Positive qty buys, negative sells."""


class SimulatedBroker(Broker):
    def __init__(self, state_file: str | Path = "paper_state.json", initial_cash: float = 100_000.0,
                 commission_bps: float = 1.0, slippage_bps: float = 2.0):
        self.path = Path(state_file)
        self.commission = commission_bps / 1e4
        self.slippage = slippage_bps / 1e4
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        else:
            self.state = {"cash": initial_cash, "positions": {}, "orders": []}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.state, indent=2))

    def equity(self, symbol, price):
        return self.state["cash"] + self.position(symbol) * price

    def position(self, symbol):
        return int(self.state["positions"].get(symbol, 0))

    def submit_market_order(self, symbol, qty, price_hint):
        if qty == 0:
            return {}
        px = price_hint * (1 + self.slippage if qty > 0 else 1 - self.slippage)
        fee = abs(qty) * px * self.commission
        self.state["cash"] -= qty * px + fee
        self.state["positions"][symbol] = self.position(symbol) + qty
        order = {"time": datetime.now(timezone.utc).isoformat(), "symbol": symbol,
                 "qty": qty, "price": round(px, 4), "fee": round(fee, 4)}
        self.state["orders"].append(order)
        self._save()
        return order


class AlpacaPaperBroker(Broker):
    """Minimal Alpaca paper-trading client. Reads keys from ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY."""

    BASE_URL = "https://paper-api.alpaca.markets"  # paper only, intentionally not configurable

    def __init__(self):
        import requests

        key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY for your paper account")
        self.http = requests.Session()
        self.http.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    def _get(self, path):
        r = self.http.get(self.BASE_URL + path, timeout=10)
        r.raise_for_status()
        return r.json()

    def equity(self, symbol, price):
        return float(self._get("/v2/account")["equity"])

    def position(self, symbol):
        r = self.http.get(f"{self.BASE_URL}/v2/positions/{symbol}", timeout=10)
        if r.status_code == 404:
            return 0
        r.raise_for_status()
        return int(float(r.json()["qty"]))

    def submit_market_order(self, symbol, qty, price_hint):
        if qty == 0:
            return {}
        body = {"symbol": symbol, "qty": abs(qty), "side": "buy" if qty > 0 else "sell",
                "type": "market", "time_in_force": "day"}
        r = self.http.post(self.BASE_URL + "/v2/orders", json=body, timeout=10)
        r.raise_for_status()
        return r.json()
