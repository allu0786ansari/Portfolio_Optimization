"""Instance library P1-P4 (pre-registered in ``config/quantum_prereg.json``).

Real instances come from the curated global universe (USD) on fixed dates before
the locked holdout; sizes above the names available - and every instance when
no curated data exists (CI, offline) - come from a seeded 5-factor model with
fat-tailed, skewed residuals. Everything is deterministic given the
pre-registered seed, and each instance carries a content hash.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf

from pfo.quantum.ir import PortfolioIR
from pfo.risk import comoments as CM

PREREG = Path(__file__).resolve().parents[3] / "config" / "quantum_prereg.json"
HOLD = 21


def load_prereg(path: Path = PREREG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def prereg_sha256(path: Path = PREREG) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@dataclass
class ReturnWindow:
    source: str
    tickers: list[str]
    x: np.ndarray  # (T, N) daily returns


def synthetic_window(n: int, seed: int, t: int = 252) -> ReturnWindow:
    rng = np.random.default_rng(seed)
    f = rng.standard_t(5, (t, 5)) * np.array([0.010, 0.006, 0.005, 0.004, 0.003])
    f[:, 0] += 0.004 * (rng.gamma(2.0, 1.0, t) - 2.0) * -0.3  # negatively skewed market factor
    b = rng.normal(0, 1, (n, 5)) * 0.4
    b[:, 0] = rng.uniform(0.5, 1.5, n)
    e = rng.standard_t(4, (t, n)) * rng.uniform(0.008, 0.02, n)
    x = f @ b.T + e + rng.normal(0.0004, 0.0003, n)
    return ReturnWindow(f"synthetic5f_s{seed}", [f"S{i:03d}" for i in range(n)], x)


def real_windows(curated_root: Path, dates: list[str]) -> list[ReturnWindow]:
    """Return windows of the global universe on the pre-registered dates (empty if no curated data)."""
    from pfo.data.curate import load_curated

    try:
        d = load_curated("C", curated_root)
    except FileNotFoundError:
        return []
    return windows_from(d, dates)


def windows_from(d: Any, dates: list[str]) -> list[ReturnWindow]:
    """252-session return windows ending on (the last session at or before) each date."""
    from pfo import holdout

    out = []
    for ds in dates:
        t = int(d.dates.searchsorted(np.datetime64(ds), side="right")) - 1
        if t < 252:
            continue
        holdout.assert_outside_holdout(d.dates[t:t + 1])
        win = d.returns.iloc[t - 251:t + 1]
        ok = win.notna().all()
        adv = d.adv.iloc[t][ok[ok].index].sort_values(ascending=False)
        names = list(adv.index)
        out.append(ReturnWindow(f"global_{ds}", names, win[names].to_numpy(float)))
    return out


def _mu_sigma(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = x.mean(axis=0) * HOLD
    mu = 0.5 * m + 0.5 * m.mean()
    return mu, LedoitWolf().fit(x).covariance_ * HOLD


def build_instance(problem: str, n: int, win: ReturnWindow, rep: int, cfg: dict) -> PortfolioIR:
    x = win.x[:, :n]
    tickers = win.tickers[:n]
    mu, sigma = _mu_sigma(x)
    name = f"{problem}_N{n}_r{rep}_{win.source}"
    c = cfg[problem]
    kw: dict = {"name": name, "problem": problem, "tickers": tickers, "mu": mu, "sigma": sigma,
                "meta": {"source": win.source, "rep": rep}}
    if problem == "P1":
        kw.update(k=max(2, int(round(c["k_fraction"] * n))), theta=tuple(c["theta"]))
    else:
        kw.update(bits=c["bits"], lots=c["lots_per_asset"] * n, gamma=c["gamma"])
    if problem == "P2":
        kw.update(kappa=c["kappa"], w0=np.full(n, 1.0 / n))
    if problem == "P3":
        s3 = CM.shrink(CM.sample_coskewness(x), CM.factor_coskewness(x), 0.5) * HOLD**1.5
        k4 = CM.shrink(CM.sample_cokurtosis(x), CM.factor_cokurtosis(x), 0.5) * HOLD**2
        kw.update(coskew=s3, cokurt=k4)
    if problem == "P4":
        kw.update(w0=np.full(n, 1.0 / n), eta=np.full(n, float(c["eta"])))
    return PortfolioIR(**kw)


def instance_library(prereg: dict, curated_root: Path | None = None, max_size: int | None = None,
                     classes: tuple[str, ...] = ("P1", "P2", "P3", "P4")) -> list[PortfolioIR]:
    cfg = prereg["instances"]
    seed = int(cfg["seed"])
    real = real_windows(curated_root, ["2019-06-28", "2023-06-30"]) if curated_root else []
    out = []
    for problem in classes:
        for n in cfg[problem]["sizes"]:
            if max_size and n > max_size:
                continue
            for rep in range(cfg[problem]["per_size"]):
                win = real[rep] if rep < len(real) and real[rep].x.shape[1] >= n else synthetic_window(
                    n, seed + 7919 * rep + n)
                out.append(build_instance(problem, n, win, rep, cfg))
    return out
