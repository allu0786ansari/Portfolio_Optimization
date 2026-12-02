"""Paper trader: champion / canary accounts, shadow decisions, ledger.

Timing matches the backtests: decide at the close of day t with rows <= t, trade at
the open of t+1, mark to market at every close. Accounts follow registry aliases:
the first ``round(canary_fraction * accounts)`` accounts run the ``canary`` model
when one is set, the others the ``champion``; the ``shadow`` model is decided and
logged but never traded. ``on_rebalance`` lets the promotion workflow advance (and
roll back) after each rebalance with the alerts active at that moment.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pfo.mlops.registry import Registry
from pfo.mlops.specs import build_strategy
from pfo.paper.broker import Broker, SimulatedBroker
from pfo.strategies.base import History, Strategy


@dataclass
class Account:
    id: str
    cash: float
    shares: dict[str, float] = field(default_factory=dict)
    pending: dict[str, float] = field(default_factory=dict)
    model: str | None = None
    nav: float = 0.0


@dataclass
class Ledger:
    nav: list[dict[str, Any]] = field(default_factory=list)
    fills: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def frames(self) -> dict[str, pd.DataFrame]:
        return {k: pd.DataFrame(getattr(self, k)) for k in ("nav", "fills", "decisions", "events")}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as con:
            for k, df in self.frames().items():
                if len(df):
                    df.to_sql(k, con, if_exists="replace", index=False)


class PaperTrader:
    def __init__(self, d: Any, registry: Registry, n_accounts: int = 4, capital: float = 1e5,
                 canary_fraction: float = 0.25, rebalance: int = 21, broker: Broker | None = None) -> None:
        self.d = d
        self.reg = registry
        self.broker = broker or SimulatedBroker()
        self.rebalance = rebalance
        self.n_canary = int(round(canary_fraction * n_accounts))
        self.accounts = [Account(f"acct-{i}", float(capital)) for i in range(n_accounts)]
        self.capital = float(capital)
        self.ledger = Ledger()
        self.returns = d.returns.to_numpy(float)
        self.close = d.close.to_numpy(float)
        self.open = d.open.reindex(columns=d.close.columns).to_numpy(float)
        self.elig = d.eligible.reindex_like(d.close).fillna(False).to_numpy(bool)
        self.tickers = list(d.close.columns)
        self.exchange = dict(zip(self.tickers, d.assets.reindex(self.tickers)["exchange"].astype(str), strict=True))
        self.last_px = np.full(len(self.tickers), np.nan)
        self._strategies: dict[str, Strategy] = {}
        self.prev_w: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ helpers
    def _strategy(self, model: str) -> Strategy:
        if model not in self._strategies:
            self._strategies[model] = build_strategy(self.reg.resolve(model)[1]["spec"])
        return self._strategies[model]

    def _model_for(self, i: int) -> tuple[str, str]:
        al = self.reg.aliases()
        if i < self.n_canary and al.get("canary"):
            return "canary", al["canary"]
        return "champion", al["champion"]

    def _decide(self, model: str, t: int) -> np.ndarray:
        h = History(t=t, returns=self.returns[: t + 1], features_now=None,
                    prev_weights=self.prev_w.get(model, np.zeros(len(self.tickers))), date=self.d.dates[t],
                    eligible=self.elig[t])
        w = np.clip(np.nan_to_num(np.asarray(self._strategy(model).decide(h), float)), 0, None)
        w[~self.elig[t]] = 0.0
        if w.sum() > 1:
            w = w / w.sum()
        self.prev_w[model] = w
        return w

    def _market(self, t: int) -> dict[str, Any]:
        def row(df: pd.DataFrame) -> dict[str, float]:
            return dict(zip(self.tickers, df.reindex(columns=self.tickers).iloc[t].to_numpy(float), strict=True))

        return {"exchange": self.exchange, "spread": row(self.d.spread), "sigma": row(self.d.vol), "adv": row(self.d.adv)}

    def _value(self, a: Account) -> float:
        px = dict(zip(self.tickers, self.last_px, strict=True))
        return a.cash + sum(q * px[t] for t, q in a.shares.items() if np.isfinite(px[t]))

    # ------------------------------------------------------------------ one session
    def step(self, t: int, decide: bool, on_rebalance: Callable[[pd.Timestamp], list[str]] | None = None) -> None:
        date = self.d.dates[t]
        op = self.open[t]
        cl = self.close[t]
        # 1. execute yesterday's orders at today's open
        px_open = {tk: (op[j] if np.isfinite(op[j]) else cl[j]) for j, tk in enumerate(self.tickers)}
        mkt = self._market(t) if any(a.pending for a in self.accounts) else {}
        for a in self.accounts:
            if not a.pending:
                continue
            for f in self.broker.execute(a.pending, px_open, mkt):
                a.shares[f.ticker] = a.shares.get(f.ticker, 0.0) + f.shares
                a.cash -= f.shares * f.price + f.cost
                self.ledger.fills.append({"account": a.id, "date": date, "ticker": f.ticker, "shares": f.shares,
                                          "price": f.price, "cost": f.cost, "broker": self.broker.name})
            a.pending = {}
        # 2. mark to market at the close
        self.last_px = np.where(np.isfinite(cl), cl, self.last_px)
        for a in self.accounts:
            nav = self._value(a)
            ret = nav / a.nav - 1 if a.nav > 0 else 0.0
            a.nav = nav
            self.ledger.nav.append({"account": a.id, "date": date, "nav": nav, "ret": ret, "model": a.model})
        # 3. decide at the close, orders for tomorrow's open
        if not decide:
            return
        decisions: dict[str, np.ndarray] = {}
        for i, a in enumerate(self.accounts):
            alias, model = self._model_for(i)
            if model not in decisions:
                decisions[model] = self._decide(model, t)
            w = decisions[model]
            a.model = model
            px = self.last_px
            target = {tk: (w[j] * a.nav / px[j]) if (w[j] > 0 and np.isfinite(px[j]) and px[j] > 0) else 0.0
                      for j, tk in enumerate(self.tickers)}
            a.pending = {tk: target.get(tk, 0.0) - a.shares.get(tk, 0.0)
                         for tk in set(target) | set(a.shares) if abs(target.get(tk, 0.0) - a.shares.get(tk, 0.0)) > 1e-9}
            self.ledger.decisions.append({"account": a.id, "date": date, "alias": alias, "model": model,
                                          "n_names": int((w > 0).sum()), "invested": float(w.sum()),
                                          "top": json.dumps(_top(w, self.tickers))})
        shadow = self.reg.aliases().get("shadow")
        if shadow:
            w = self._decide(shadow, t)
            self.ledger.decisions.append({"account": "shadow", "date": date, "alias": "shadow", "model": shadow,
                                          "n_names": int((w > 0).sum()), "invested": float(w.sum()),
                                          "top": json.dumps(_top(w, self.tickers))})
        if on_rebalance is not None:
            for ev in on_rebalance(date):
                self.ledger.events.append({"date": date, "event": ev})

    def run(self, start_row: int, end_row: int,
            on_rebalance: Callable[[pd.Timestamp], list[str]] | None = None) -> Ledger:
        for a in self.accounts:
            a.nav = self.capital
        for t in range(start_row, end_row + 1):
            self.step(t, decide=(t - start_row) % self.rebalance == 0 and t < end_row, on_rebalance=on_rebalance)
        return self.ledger


def _top(w: np.ndarray, tickers: list[str], k: int = 5) -> dict[str, float]:
    idx = np.argsort(-w)[:k]
    return {tickers[i]: round(float(w[i]), 4) for i in idx if w[i] > 0}
