"""Share-based, event-driven backtester (Phase 1).

Where the Phase 0 simulator works with weights on one calendar, this engine
keeps **shares and cash in the base currency** and executes every asset on
its **own exchange's sessions**:

* a decision is taken at the close of calendar row *t* (the universe's
  decision instant) using rows <= *t* only;
* the order for asset *i* executes on the ``lag``-th session of *i*'s exchange
  strictly after *t*, at that session's **open** (default) or **close**;
  across a holiday the order simply waits for the next session;
* ``sizing="decision"`` (default, realistic): the order size in shares is
  fixed at decision time from NAV and prices at *t*; price moves until the
  execution change the realised weights and cash. ``sizing="execution"``
  re-sizes at the execution price (the idealisation used by weight-based
  engines - used to validate against them);
* costs come from a per-order model (commission + half-spread + square-root
  impact, ``pfo.backtest.costs``) and are paid from cash;
* a held asset without a price is valued at its last price and cannot trade
  (suspension); after ``suspend_limit`` consecutive rows without a price the
  position is closed at that last price and recorded in ``forced_exits``.
  The rule only looks backwards; closing at the last price is optimistic
  for bankruptcies (the Yahoo pools contain few of them - see the data card).

A later decision replaces any order of the same asset that has not executed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd


class OrderCostModel(Protocol):
    def rate(self, value: np.ndarray, exchange: np.ndarray, spread: np.ndarray, sigma: np.ndarray,
             adv: np.ndarray) -> np.ndarray: ...


@dataclass
class EngineInputs:
    dates: pd.DatetimeIndex
    tickers: list[str]
    close: np.ndarray  # (T, N) base currency, NaN = no price
    open: np.ndarray
    session: np.ndarray  # (T, N) bool: asset's exchange open (asset tradable)
    exchange: np.ndarray  # (N,) exchange code
    spread: np.ndarray
    sigma: np.ndarray
    adv: np.ndarray

    @classmethod
    def from_curated(cls, d: Any) -> EngineInputs:  # d: CuratedData (not imported: avoids a cycle)
        cols = list(d.close.columns)
        return cls(
            dates=pd.DatetimeIndex(d.close.index), tickers=cols,
            close=d.close.to_numpy(float, copy=True), open=d.open.reindex(columns=cols).to_numpy(float, copy=True),
            session=d.session.reindex(columns=cols).to_numpy(bool, copy=True),
            exchange=d.assets.reindex(cols)["exchange"].to_numpy(str, copy=True),
            spread=d.spread.reindex(columns=cols).to_numpy(float, copy=True),
            sigma=d.vol.reindex(columns=cols).to_numpy(float, copy=True),
            adv=d.adv.reindex(columns=cols).to_numpy(float, copy=True),
        )

    @classmethod
    def from_prices(cls, prices: pd.DataFrame, exchange: str = "NYSE") -> EngineInputs:
        """Single-calendar inputs from a close panel (open = close; no spread/ADV information)."""
        c = prices.to_numpy(float, copy=True)
        t, n = c.shape
        return cls(dates=pd.DatetimeIndex(prices.index), tickers=list(prices.columns), close=c, open=c.copy(),
                   session=np.isfinite(c), exchange=np.full(n, exchange), spread=np.full((t, n), np.nan),
                   sigma=np.full((t, n), np.nan), adv=np.full((t, n), np.nan))


@dataclass(frozen=True)
class EngineConfig:
    execution: str = "open"  # "open" | "close"
    lag: int = 1  # execution on the lag-th own session after the decision
    sizing: str = "decision"  # "decision" | "execution"
    initial_nav: float = 1_000_000.0
    integer_shares: bool = False
    suspend_limit: int = 10

    def __post_init__(self) -> None:
        if self.execution not in ("open", "close"):
            raise ValueError("execution must be 'open' or 'close'")
        if self.sizing not in ("decision", "execution"):
            raise ValueError("sizing must be 'decision' or 'execution'")
        if self.lag < 1:
            raise ValueError("lag must be >= 1 (a decision cannot trade at its own close)")


@dataclass
class EventResult:
    nav: pd.Series
    net_returns: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series  # traded value / NAV, per day
    costs: pd.Series  # costs / NAV, per day
    weights: pd.DataFrame  # end-of-day weights on days with executions
    forced_exits: list[tuple[str, str]] = field(default_factory=list)
    min_cash_frac: float = 0.0

    @property
    def equity(self) -> pd.Series:
        return (1.0 + self.net_returns).cumprod()


def _exec_rows(session: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(session[:, i]) for i in range(session.shape[1])]


def run_events(
    target_weights: pd.DataFrame,
    inp: EngineInputs,
    cost_model: OrderCostModel,
    config: EngineConfig | None = None,
    end: int | None = None,
) -> EventResult:
    cfg = config or EngineConfig()
    tw = target_weights.reindex(columns=inp.tickers).fillna(0.0).sort_index()
    w_all = tw.to_numpy(float)
    if (w_all < -1e-12).any() or (w_all.sum(axis=1) > 1 + 1e-6).any():
        raise ValueError("targets must be long-only with weights summing to <= 1")
    dec_rows = inp.dates.get_indexer(tw.index)
    if (dec_rows < 0).any():
        raise KeyError("decision dates not on the input calendar")
    n_rows, n = inp.close.shape
    last_row = n_rows - 1 if end is None else end
    decisions = dict(zip(dec_rows.tolist(), w_all, strict=True))
    sess_rows = _exec_rows(inp.session)

    shares = np.zeros(n)
    cash = cfg.initial_nav
    last_px = np.full(n, np.nan)
    pend_row = np.full(n, -1, dtype=int)
    pend_val = np.zeros(n)  # target shares (decision sizing) or target weight (execution sizing)

    first = int(dec_rows.min())
    out_dates, navs, gross, tov, costs = [], [], [], [], []
    post_w: dict[pd.Timestamp, np.ndarray] = {}
    forced: list[tuple[str, str]] = []
    min_cash = 0.0
    nav_prev = cfg.initial_nav
    nan_run = np.zeros(n, dtype=int)

    def holdings_value(px: np.ndarray) -> float:
        v = shares * np.where(np.isfinite(px), px, last_px)
        return float(np.nansum(v))

    def execute(due: np.ndarray, px: np.ndarray, s: int) -> tuple[float, float]:
        nonlocal cash
        due = due & np.isfinite(px)
        if not due.any():
            return 0.0, 0.0
        if cfg.sizing == "decision":
            target = pend_val[due]
        else:
            nav_now = cash + holdings_value(px)
            target = pend_val[due] * nav_now / px[due]
        if cfg.integer_shares:
            target = np.floor(target)
        dq = target - shares[due]
        value = dq * px[due]
        rate = cost_model.rate(value, inp.exchange[due], inp.spread[s, due], inp.sigma[s, due], inp.adv[s, due])
        cost = float(np.sum(np.abs(value) * rate))
        if cfg.sizing == "execution" and cost > 0:
            # pay the cost pro rata from the new positions, as weight-based engines do
            nav_now = cash + holdings_value(px)
            target = target * (nav_now - cost) / nav_now
            dq = target - shares[due]
            value = dq * px[due]
        cash -= float(value.sum()) + cost
        shares[due] = target
        pend_row[due] = -1
        return float(np.abs(value).sum()), cost

    for s in range(first, last_row + 1):
        traded, paid = 0.0, 0.0
        px_c = inp.close[s]
        nan_run = np.where(np.isfinite(px_c), 0, nan_run + 1)
        if s > first:
            dead = (shares != 0) & (nan_run >= cfg.suspend_limit)
            if dead.any():
                cash += float(np.sum(shares[dead] * last_px[dead]))
                for j in np.flatnonzero(dead):
                    forced.append((inp.tickers[int(j)], str(inp.dates[s].date())))
                shares[dead] = 0.0
                pend_row[dead] = -1
            due = pend_row == s
            if due.any() and cfg.execution == "open":
                t_o, c_o = execute(due, inp.open[s], s)
                traded += t_o
                paid += c_o
        ok = np.isfinite(px_c)
        last_px[ok] = px_c[ok]
        if s > first:
            due = pend_row == s
            if due.any() and cfg.execution == "close":
                t_c, c_c = execute(due, px_c, s)
                traded += t_c
                paid += c_c
        nav = cash + holdings_value(px_c)
        min_cash = min(min_cash, cash / nav if nav > 0 else 0.0)
        if s > first:
            out_dates.append(inp.dates[s])
            navs.append(nav)
            gross.append((nav + paid) / nav_prev - 1.0)
            tov.append(traded / nav_prev)
            costs.append(paid / nav_prev)
            if traded > 0:
                post_w[inp.dates[s]] = shares * last_px / nav
        nav_prev = nav
        if s in decisions:
            w = decisions[s]
            for i in range(n):
                rows = sess_rows[i]
                k = int(np.searchsorted(rows, s, side="right")) + cfg.lag - 1
                if k >= len(rows):
                    pend_row[i] = -1
                    continue
                if w[i] == 0 and shares[i] == 0:
                    pend_row[i] = -1
                    continue
                pend_row[i] = int(rows[k])
                if cfg.sizing == "decision":
                    pend_val[i] = w[i] * nav / px_c[i] if np.isfinite(px_c[i]) and px_c[i] > 0 else 0.0
                else:
                    pend_val[i] = w[i]

    idx = pd.DatetimeIndex(out_dates)
    nav_s = pd.Series(navs, index=idx, name="nav")
    prev = pd.Series(np.r_[cfg.initial_nav, navs[:-1]], index=idx)
    return EventResult(
        nav=nav_s,
        net_returns=(nav_s / prev - 1.0).rename("net"),
        gross_returns=pd.Series(gross, index=idx, name="gross"),
        turnover=pd.Series(tov, index=idx, name="turnover"),
        costs=pd.Series(costs, index=idx, name="cost"),
        weights=pd.DataFrame.from_dict(post_w, orient="index", columns=inp.tickers),
        forced_exits=forced,
        min_cash_frac=min_cash,
    )

