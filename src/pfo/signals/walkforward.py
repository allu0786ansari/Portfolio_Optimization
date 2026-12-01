"""Walk-forward (deployable) signals: what a live system would have known on each date.

Phase 2 admitted signals with CPCV, which trains on data before *and after* a
test block - right for measuring predictability, wrong as an input to a
backtest. Here every prediction for calendar year *Y* comes from models
trained only on decision dates before *Y* (minus the label-overlap purge):

* Ridge and LightGBM are retrained every January on an expanding window;
* the 12-1 momentum rule needs no training;
* the three are blended by the point-in-time IC-weighted ensemble;
* scores become expected excess returns ``mu`` and an uncertainty ``width``
  through the time-ordered conformal calibration of Phase 2 (80 % interval,
  half-width), so ``mu`` and ``width`` on date *d* use only targets realised
  by *d*.

The result (``SignalBook``) feeds the Phase 3 optimisers (expected returns,
robust/Black-Litterman uncertainty) and the RL observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger

from pfo.signals.conformal import conformal_intervals
from pfo.signals.evaluate import ForecastResult, ic_weighted_ensemble
from pfo.signals.metrics import rank_ic_series, stationary_bootstrap_mean_ci
from pfo.signals.models import FactorRule, Forecaster, LGBMForecaster, RidgeForecaster
from pfo.signals.panel import SignalPanel


@dataclass
class SignalBook:
    h: int
    dates: pd.DatetimeIndex  # panel decision dates
    rows: np.ndarray  # their calendar rows
    tickers: list[str]
    score: np.ndarray  # (D, N) ensemble score
    mu: np.ndarray  # (D, N) expected h-day excess return
    width: np.ndarray  # (D, N) half-width of the 80 % conformal interval
    first_oos: pd.Timestamp
    members: dict[str, np.ndarray]  # walk-forward scores of each member

    def at_row(self, row: int) -> tuple[np.ndarray, np.ndarray] | None:
        """(mu, width) of the latest decision date on or before calendar ``row`` (None before signals exist)."""
        k = int(np.searchsorted(self.rows, row, side="right")) - 1
        if k < 0 or not np.isfinite(self.mu[k]).any():
            return None
        return self.mu[k], self.width[k]

    def deployment_ic(self, panel: SignalPanel, n_boot: int = 1000) -> dict:
        """Rank IC of the walk-forward scores over the OOS dates (the deployment test of Phase 2's signals)."""
        out = {}
        oos = self.dates >= self.first_oos
        for name, s in {**self.members, "ensemble": self.score}.items():
            ric = rank_ic_series(s[oos], panel.y[self.h][oos])
            lo, hi, p = stationary_bootstrap_mean_ci(ric, panel.purge(self.h) + 1, n_boot=n_boot)
            out[name] = {"rank_ic": float(np.nanmean(ric)), "ci": [lo, hi], "p": p}
        return out


def walk_forward_scores(panel: SignalPanel, model: Forecaster, h: int, first_year: int,
                        last_row: int | None = None) -> np.ndarray:
    """Scores for every decision date from ``first_year`` on, each year predicted by a model fitted before it."""
    out = np.full((panel.n_dates, len(panel.tickers)), np.nan)
    years = pd.DatetimeIndex(panel.dates).year
    purge = panel.purge(h)
    usable = np.arange(panel.n_dates) if last_row is None else np.flatnonzero(panel.rows <= last_row)
    for year in range(first_year, int(years[usable].max()) + 1):
        test = usable[years[usable] == year]
        if len(test) == 0:
            continue
        train = np.arange(0, max(0, int(test[0]) - purge))
        if not model.needs_fit:
            out[test] = model.predict(panel, test, h)
            continue
        if len(train) < 52:
            continue
        model.fit(panel, train, h)
        out[test] = model.predict(panel, test, h)
    return out


def build_signal_book(panel: SignalPanel, h: int = 21, first_year: int | None = None,
                      last_row: int | None = None, seed: int = 0) -> SignalBook:
    years = pd.DatetimeIndex(panel.dates).year
    first_year = first_year or int(years.min()) + 2
    members: dict[str, Forecaster] = {
        "ridge": RidgeForecaster(),
        "lightgbm": LGBMForecaster(seed=seed),
        "momentum_12_1": FactorRule("mom_12_1", 1.0, "momentum_12_1"),
    }
    scores: dict[str, np.ndarray] = {}
    for name, m in members.items():
        scores[name] = walk_forward_scores(panel, m, h, first_year, last_row)
        logger.info(f"{panel.universe}: walk-forward {name} from {first_year}")
    results = []
    for name, s in scores.items():
        r = ForecastResult(name)
        r.oos[h] = s
        results.append(r)
    ens = ic_weighted_ensemble(panel, results, h, shrink=0.5)
    first_oos = pd.Timestamp(f"{first_year}-01-01")
    ens[panel.dates < first_oos] = np.nan
    vol = panel.vol if panel.vol is not None else np.full(ens.shape, np.nan)
    conf = conformal_intervals(ens, panel.y[h], vol, h, panel.purge(h), alpha=0.2, window=104, min_cal=26)
    width = (conf.upper - conf.lower) / 2.0
    return SignalBook(h=h, dates=panel.dates, rows=panel.rows, tickers=panel.tickers, score=ens, mu=conf.point,
                      width=width, first_oos=first_oos, members=scores)
