"""Cross-sectional forecasters (Phase 2, week 6).

Every forecaster predicts a **cross-sectional score** for each eligible name
on each decision date: higher = larger expected *h*-day excess return. Scores
are what the rank-IC rule judges; conversion to return units for the
optimiser happens in ``pfo.signals.conformal`` (PIT calibration).

* ``FactorRule`` - a fixed, untrained rule (12-1 momentum, low volatility,
  short-term reversal). Honest baselines: a learned model has to beat them.
* ``RidgeForecaster`` - linear model on the rank-Gauss features; alpha chosen
  on an inner, purged, time-ordered validation split of the training dates.
* ``LGBMForecaster`` - gradient-boosted trees with early stopping on the same
  inner split; can use interactions with the macro state.

Training data are only the (date, name) pairs on the training dates given by
the CPCV split; the inner validation split is taken from the *latest*
training dates, separated by the purge gap.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from pfo.signals.panel import SignalPanel


class Forecaster(ABC):
    name: str = "forecaster"
    needs_fit: bool = True

    def fit(self, panel: SignalPanel, train_idx: np.ndarray, h: int) -> None:  # noqa: B027 - optional
        """Estimate parameters on the training decision dates only."""

    @abstractmethod
    def predict(self, panel: SignalPanel, idx: np.ndarray, h: int) -> np.ndarray:
        """Scores (len(idx), N); NaN for names not eligible."""


def inner_split(train_idx: np.ndarray, purge: int, frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Latest ``frac`` of the training dates as validation, with a purge gap before it."""
    t = np.sort(train_idx)
    n_val = max(1, int(len(t) * frac))
    val = t[-n_val:]
    fit = t[: max(0, len(t) - n_val - purge)]
    return fit, val


class FactorRule(Forecaster):
    """Score = sign * feature (already cross-sectionally rank-Gauss transformed)."""

    needs_fit = False

    def __init__(self, feature: str, sign: float = 1.0, name: str | None = None) -> None:
        self.feature = feature
        self.sign = sign
        self.name = name or f"rule_{feature}"

    def predict(self, panel: SignalPanel, idx: np.ndarray, h: int) -> np.ndarray:
        j = panel.feature_names.index(self.feature)
        out = self.sign * panel.X[idx, :, j]
        return np.where(panel.eligible[idx], out, np.nan)


class RidgeForecaster(Forecaster):
    name = "ridge"

    def __init__(self, alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0)) -> None:
        self.alphas = alphas
        self.coef_: np.ndarray | None = None
        self.alpha_: float | None = None

    @staticmethod
    def _solve(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        f = x.shape[1]
        return np.linalg.solve(x.T @ x + alpha * np.eye(f), x.T @ y)

    def fit(self, panel: SignalPanel, train_idx: np.ndarray, h: int) -> None:
        fit_idx, val_idx = inner_split(train_idx, panel.purge(h))
        xf, yf = panel.samples(fit_idx, h)
        xv, yv = panel.samples(val_idx, h)
        best, best_score = self.alphas[0], -np.inf
        for a in self.alphas:
            if len(yf) < 50 or len(yv) < 20:
                break
            b = self._solve(xf, yf, a)
            score = np.corrcoef(xv @ b, yv)[0, 1]
            if np.isfinite(score) and score > best_score:
                best, best_score = a, score
        x, y = panel.samples(train_idx, h)
        self.alpha_ = best
        self.coef_ = self._solve(x, y, best)

    def predict(self, panel: SignalPanel, idx: np.ndarray, h: int) -> np.ndarray:
        assert self.coef_ is not None, "fit first"
        x = np.nan_to_num(panel.X[idx], nan=0.0)
        out = x @ self.coef_
        return np.where(panel.eligible[idx], out, np.nan)


class LGBMForecaster(Forecaster):
    name = "lightgbm"

    def __init__(self, params: dict[str, Any] | None = None, n_estimators: int = 400, seed: int = 0) -> None:
        self.params = {
            "objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200,
            "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10.0,
            "verbosity": -1, "seed": seed, "deterministic": True, "num_threads": 2,
        }
        self.params.update(params or {})
        self.n_estimators = n_estimators
        self.model: Any = None

    def fit(self, panel: SignalPanel, train_idx: np.ndarray, h: int) -> None:
        import lightgbm as lgb

        fit_idx, val_idx = inner_split(train_idx, panel.purge(h))
        xf, yf = panel.samples(fit_idx, h)
        xv, yv = panel.samples(val_idx, h)
        dtrain = lgb.Dataset(xf, yf, free_raw_data=True)
        dval = lgb.Dataset(xv, yv, reference=dtrain)
        booster = lgb.train(self.params, dtrain, num_boost_round=self.n_estimators, valid_sets=[dval],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
        rounds = max(20, booster.best_iteration or self.n_estimators)
        x, y = panel.samples(train_idx, h)  # refit on all training dates with the chosen size
        self.model = lgb.train(self.params, lgb.Dataset(x, y), num_boost_round=rounds)

    def predict(self, panel: SignalPanel, idx: np.ndarray, h: int) -> np.ndarray:
        assert self.model is not None, "fit first"
        d, n, f = panel.X[idx].shape
        x = np.nan_to_num(panel.X[idx].reshape(-1, f), nan=0.0)
        out = self.model.predict(x).reshape(d, n)
        return np.where(panel.eligible[idx], out, np.nan)


def baseline_rules() -> list[Forecaster]:
    return [
        FactorRule("mom_12_1", 1.0, "rule_momentum_12_1"),
        FactorRule("vol_63d", -1.0, "rule_low_volatility"),
        FactorRule("reversal_5d", 1.0, "rule_reversal_5d"),
    ]
