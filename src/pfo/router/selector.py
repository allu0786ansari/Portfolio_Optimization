"""Learned algorithm selection (proposal section 10.3).

Per solver: gradient-boosted quantile regressors (q = 0.5, 0.9) of
log10(gap + 1e-6) and log10(seconds) on instance features. The router picks the
solver(s) with the best predicted utility

    U(s) = -E[gap_s] - alpha * E[time_s] - beta * E[cost_s],   E[time_s] <= SLA

(E[.] = the median forecast). A bootstrap ensemble gives a Thompson-sampling
shadow choice, logged but never used for the response.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from pfo.router.features import FEATURES

EPS = 1e-6
VERSION = "router-selector/1"


MIN_ROWS_MODEL = 8  # fewer training rows -> constant quantile forecast


class ConstantQuantile:
    """Fallback for solvers with very few training rows (e.g. gate-model simulators that only fit tiny instances)."""

    def __init__(self, q: float) -> None:
        self.q = q
        self.value = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> ConstantQuantile:
        self.value = float(np.quantile(y, self.q)) if len(y) else 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(np.atleast_2d(X)), self.value)


def _gbr(q: float, seed: int, n_rows: int = 1_000) -> Any:
    if n_rows < MIN_ROWS_MODEL:
        return ConstantQuantile(q)
    # subsampling needs out-of-bag rows on every stage; keep it only when there are enough rows
    return GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=150, max_depth=3, learning_rate=0.05,
                                     subsample=0.8 if n_rows >= 20 else 1.0,
                                     min_samples_leaf=min(3, max(1, n_rows // 4)), random_state=seed)


@dataclass
class SolverModel:
    solver: str
    gap: dict[float, Any]
    time: dict[float, Any]
    boot_gap: list[Any] = field(default_factory=list)
    n_train: int = 0


@dataclass
class Selector:
    models: dict[str, SolverModel]
    alpha: float
    beta: float
    version: str = VERSION
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(cls, table: pd.DataFrame, alpha: float, beta: float, n_boot: int = 20, seed: int = 0,
            gap_col: str = "gap", time_col: str = "seconds") -> Selector:
        """``table``: one row per (instance, solver) with FEATURES, ``solver``, gap and seconds columns."""
        models = {}
        rng = np.random.default_rng(seed)
        for solver, g in table.groupby("solver"):
            X = g[FEATURES].to_numpy(float)
            yg = np.log10(g[gap_col].clip(lower=0).fillna(1e3).clip(upper=1e3).to_numpy(float) + EPS)
            yt = np.log10(g[time_col].clip(lower=1e-4).to_numpy(float))
            n = len(g)
            gm = {q: _gbr(q, seed, n).fit(X, yg) for q in (0.5, 0.9)}
            tm = {q: _gbr(q, seed, n).fit(X, yt) for q in (0.5, 0.9)}
            boots = []
            for b in range(n_boot):
                idx = rng.integers(0, len(g), len(g))
                boots.append(_gbr(0.5, seed + 1 + b, n).fit(X[idx], yg[idx]))
            models[str(solver)] = SolverModel(str(solver), gm, tm, boots, len(g))
        return cls(models, alpha, beta, meta={"n_rows": len(table), "solvers": sorted(models)})

    # ------------------------------------------------------------------ prediction
    def predict(self, feats: dict[str, float], solvers: list[str]) -> pd.DataFrame:
        x = np.array([[feats[k] for k in FEATURES]], float)
        rows = []
        for s in solvers:
            m = self.models.get(s)
            if m is None:
                continue
            g50, g90 = (float(10 ** m.gap[q].predict(x)[0] - EPS) for q in (0.5, 0.9))
            t50, t90 = (float(10 ** m.time[q].predict(x)[0]) for q in (0.5, 0.9))
            rows.append({"solver": s, "gap_q50": max(g50, 0.0), "gap_q90": max(g90, 0.0), "time_q50": t50,
                         "time_q90": t90})
        df = pd.DataFrame(rows)
        if len(df):
            df["utility"] = -df["gap_q50"] - self.alpha * df["time_q50"]
        return df

    def rank(self, feats: dict[str, float], solvers: list[str], time_budget_s: float,
             cost_usd: dict[str, float] | None = None) -> pd.DataFrame:
        df = self.predict(feats, solvers)
        if df.empty:
            return df
        if cost_usd:
            df["utility"] -= self.beta * df["solver"].map(cost_usd).fillna(0.0)
        df["within_sla"] = df["time_q50"] <= time_budget_s
        return df.sort_values(["within_sla", "utility"], ascending=[False, False]).reset_index(drop=True)

    def thompson(self, feats: dict[str, float], solvers: list[str], rng: np.random.Generator) -> str | None:
        x = np.array([[feats[k] for k in FEATURES]], float)
        best, best_u = None, -np.inf
        for s in solvers:
            m = self.models.get(s)
            if m is None or not m.boot_gap:
                continue
            g = float(10 ** m.boot_gap[int(rng.integers(len(m.boot_gap)))].predict(x)[0] - EPS)
            u = -max(g, 0.0) - self.alpha * float(10 ** m.time[0.5].predict(x)[0])
            if u > best_u:
                best, best_u = s, u
        return best

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        path.with_suffix(".json").write_text(json.dumps({"version": self.version, "alpha": self.alpha,
                                                         "beta": self.beta, **self.meta}, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> Selector:
        obj = joblib.load(path)
        if not isinstance(obj, Selector):
            raise TypeError(f"{path} is not a router selector")
        return obj
