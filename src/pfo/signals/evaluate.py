"""CPCV evaluation of forecasters and the point-in-time ensemble.

Splits are made over **decision dates** (``pfo.backtest.cpcv``): ``n_groups``
contiguous groups, every choice of ``k_test`` test groups, training dates
purged and embargoed by ``purge(max h)`` dates around each test group (the
label of a date spans ``lag + h`` sessions). One purge is used for all
horizons so every model is judged on the same splits.

For each forecaster that needs training, each split's model predicts only
its test dates; a date is a test date in ``C(n_groups-1, k_test-1)`` splits.
The **OOS prediction** of a date is the average of those splits' scores; the
**path** predictions chain one split per group (``path_assignment``) and give
a distribution of rank ICs. Untrained rules predict every date directly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from loguru import logger

from pfo.backtest.cpcv import cpcv_splits, group_bounds, path_assignment
from pfo.signals.metrics import SignalScore, rank_ic_series, score_signal
from pfo.signals.models import Forecaster
from pfo.signals.panel import SignalPanel, rank_gauss


@dataclass
class EvalConfig:
    n_groups: int = 6
    k_test: int = 2
    n_boot: int = 2000
    seed: int = 0
    ensemble_shrink: float = 0.5  # weight on equal weights in the IC-weighted ensemble


@dataclass
class ForecastResult:
    name: str
    oos: dict[int, np.ndarray] = field(default_factory=dict)  # h -> (D, N) averaged OOS scores
    paths: dict[int, list[np.ndarray]] = field(default_factory=dict)
    seconds: float = 0.0


def _nanmean_stack(arrs: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(arrs)
    cnt = np.isfinite(stack).sum(0)
    tot = np.nansum(stack, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan)


def run_forecaster(panel: SignalPanel, f: Forecaster, cfg: EvalConfig) -> ForecastResult:
    t0 = time.time()
    res = ForecastResult(f.name)
    all_idx = np.arange(panel.n_dates)
    if not f.needs_fit:
        for h in panel.horizons:
            pred = f.predict(panel, all_idx, h)
            res.oos[h] = pred
            res.paths[h] = [pred] * len(path_assignment(cfg.n_groups, cfg.k_test))
        res.seconds = time.time() - t0
        return res
    purge = max(panel.purge(h) for h in panel.horizons)
    splits = cpcv_splits(panel.n_dates, cfg.n_groups, cfg.k_test, purge=purge, embargo=purge)
    per_split: dict[int, list[np.ndarray]] = {h: [] for h in panel.horizons}
    for sp in splits:
        for h in panel.horizons:
            f.fit(panel, sp.train_idx, h)
            out = np.full((panel.n_dates, len(panel.tickers)), np.nan)
            out[sp.test_idx] = f.predict(panel, sp.test_idx, h)
            per_split[h].append(out)
    table = path_assignment(cfg.n_groups, cfg.k_test)
    bounds = group_bounds(panel.n_dates, cfg.n_groups)
    for h in panel.horizons:
        res.oos[h] = _nanmean_stack(per_split[h])
        paths = []
        for p in range(table.shape[0]):
            pp = np.full((panel.n_dates, len(panel.tickers)), np.nan)
            for g, (lo, hi) in enumerate(bounds):
                pp[lo:hi] = per_split[h][table[p, g]][lo:hi]
            paths.append(pp)
        res.paths[h] = paths
    res.seconds = time.time() - t0
    return res


def ic_weighted_ensemble(panel: SignalPanel, members: list[ForecastResult], h: int, shrink: float,
                         source: str = "oos", path: int | None = None) -> np.ndarray:
    """Point-in-time IC-weighted blend of cross-sectional z-scores.

    Weight of model m at date d is proportional to max(0, mean rank IC of m over
    dates <= d - purge) - i.e. only ICs whose targets were realised by date d -
    shrunk toward equal weights by ``shrink``.
    """
    preds = [m.oos[h] if source == "oos" else m.paths[h][path or 0] for m in members]
    z = [rank_gauss(p, axis=1) for p in preds]
    ics = np.stack([rank_ic_series(p, panel.y_rank[h]) for p in preds])  # (M, D)
    lag = panel.purge(h)
    n_m, n_d = ics.shape
    out = np.full_like(z[0], np.nan)
    csum = np.nancumsum(np.nan_to_num(ics, nan=0.0), axis=1)
    ccnt = np.cumsum(np.isfinite(ics), axis=1)
    for d in range(n_d):
        known = d - lag
        if known >= 10:
            mean_ic = csum[:, known] / np.maximum(ccnt[:, known], 1)
            raw = np.clip(mean_ic, 0.0, None)
            w_ic = raw / raw.sum() if raw.sum() > 0 else np.full(n_m, 1.0 / n_m)
        else:
            w_ic = np.full(n_m, 1.0 / n_m)
        w = shrink / n_m + (1 - shrink) * w_ic
        stack = np.stack([zz[d] for zz in z])
        ok = np.isfinite(stack)
        num = np.nansum(stack * w[:, None], axis=0)
        den = (ok * w[:, None]).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[d] = np.where(den > 0, num / den, np.nan)
    return out


def evaluate_panel(panel: SignalPanel, forecasters: list[Forecaster], cfg: EvalConfig,
                   ensemble_members: list[str] | None = None) -> tuple[dict[str, ForecastResult],
                                                                        dict[int, list[SignalScore]]]:
    results: dict[str, ForecastResult] = {}
    for f in forecasters:
        try:
            results[f.name] = run_forecaster(panel, f, cfg)
            logger.info(f"{panel.universe}: {f.name} done in {results[f.name].seconds:.0f}s")
        except Exception as exc:  # an optional model (e.g. no network for TSFM weights) must not kill the run
            logger.warning(f"{panel.universe}: {f.name} skipped ({type(exc).__name__}: {exc})")
    members = [results[n] for n in (ensemble_members or []) if n in results]
    if len(members) >= 2:
        ens = ForecastResult("ensemble_ic_weighted")
        n_paths = len(path_assignment(cfg.n_groups, cfg.k_test))
        for h in panel.horizons:
            ens.oos[h] = ic_weighted_ensemble(panel, members, h, cfg.ensemble_shrink)
            ens.paths[h] = [ic_weighted_ensemble(panel, members, h, cfg.ensemble_shrink, "path", p)
                            for p in range(n_paths)]
        results[ens.name] = ens
    scores: dict[int, list[SignalScore]] = {}
    for h in panel.horizons:
        decay = {k: v for k, v in panel.decay.items()}
        scores[h] = [score_signal(name, r.oos[h], panel.y[h], h, panel.step, panel.lag, decay, r.paths[h],
                                  n_boot=cfg.n_boot, seed=cfg.seed)
                     for name, r in results.items()]
    return results, scores
