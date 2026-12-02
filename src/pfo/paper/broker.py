"""Paper brokers: simulated execution (India and US) and the Alpaca paper API (US).

The simulated broker fills market orders at the session's open with the Phase 1
cost model (commission + half spread + square-root impact). The Alpaca broker
sends the same orders to ``paper-api.alpaca.markets`` and is used only when
``ALPACA_API_KEY_ID`` and ``ALPACA_API_SECRET_KEY`` are set; it never touches a
live-money endpoint.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from pfo.backtest.costs import MarketImpactCostModel

ALPACA_PAPER = "https://paper-api.alpaca.markets"


@dataclass
class Fill:
    ticker: str
    shares: float
    price: float
    cost: float  # currency units


class Broker(Protocol):
    name: str

    def execute(self, orders: dict[str, float], prices: dict[str, float], market: dict[str, Any]) -> list[Fill]: ...


class SimulatedBroker:
    def __init__(self, cost_model: MarketImpactCostModel | None = None, name: str = "simulated") -> None:
        self.cost = cost_model or MarketImpactCostModel()
        self.name = name

    def execute(self, orders: dict[str, float], prices: dict[str, float], market: dict[str, Any]) -> list[Fill]:
        tick = [t for t, q in orders.items() if q != 0 and np.isfinite(prices.get(t, np.nan))]
        if not tick:
            return []
        px = np.array([prices[t] for t in tick])
        q = np.array([orders[t] for t in tick])
        value = q * px
        rate = self.cost.rate(value, np.array([market["exchange"][t] for t in tick]),
                              np.array([market["spread"].get(t, np.nan) for t in tick]),
                              np.array([market["sigma"].get(t, np.nan) for t in tick]),
                              np.array([market["adv"].get(t, np.nan) for t in tick]))
        return [Fill(t, float(qi), float(p), float(abs(v) * r)) for t, qi, p, v, r in zip(tick, q, px, value, rate,
                                                                                          strict=True)]


class AlpacaPaperBroker:  # pragma: no cover - needs credentials and the network
    name = "alpaca-paper"

    def __init__(self) -> None:
        import httpx

        self.key = os.environ["ALPACA_API_KEY_ID"]
        self.secret = os.environ["ALPACA_API_SECRET_KEY"]
        self.http = httpx.Client(base_url=ALPACA_PAPER, timeout=30,
                                 headers={"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret})

    @staticmethod
    def available() -> bool:
        return bool(os.getenv("ALPACA_API_KEY_ID") and os.getenv("ALPACA_API_SECRET_KEY"))

    def execute(self, orders: dict[str, float], prices: dict[str, float], market: dict[str, Any]) -> list[Fill]:
        fills = []
        for t, q in orders.items():
            qty = round(abs(q), 4)
            if qty <= 0:
                continue
            r = self.http.post("/v2/orders", json={"symbol": t, "qty": str(qty), "side": "buy" if q > 0 else "sell",
                                                  "type": "market", "time_in_force": "day"})
            r.raise_for_status()
            fills.append(Fill(t, float(np.sign(q) * qty), float(prices.get(t, np.nan)), 0.0))
        return fills

    def account(self) -> dict[str, Any]:
        r = self.http.get("/v2/account")
        r.raise_for_status()
        return dict(r.json())
