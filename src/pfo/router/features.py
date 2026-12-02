"""Instance features for algorithm selection (pre-registered in config/router_prereg.json)."""

from __future__ import annotations

import numpy as np

from pfo.quantum.ir import Compiled

CLASSES = ("P1", "P2", "P3", "P4")
FEATURES = ["cls_P1", "cls_P2", "cls_P3", "cls_P4", "n_assets", "log_n_vars", "degree", "log_terms", "density",
            "bits", "card_ratio", "log_cond_sigma", "mean_corr", "mu_dispersion", "log_penalty_scale"]


def instance_features(c: Compiled) -> dict[str, float]:
    ir = c.ir
    n, nv = ir.n_assets, c.objective.n
    sig = np.asarray(ir.sigma, float)
    ev = np.linalg.eigvalsh(sig)
    sd = np.sqrt(np.clip(np.diag(sig), 1e-18, None))
    corr = sig / np.outer(sd, sd)
    mean_corr = float((corr.sum() - n) / max(n * (n - 1), 1))
    terms = len(c.objective.terms)
    quad_pairs = max(nv * (nv - 1) / 2, 1)
    deg2 = sum(1 for t in c.objective.terms if len(t) == 2)
    obj_scale = float(np.abs(list(c.objective.terms.values())).max()) if terms else 1.0
    f = {f"cls_{k}": float(ir.problem == k) for k in CLASSES}
    f.update({
        "n_assets": float(n),
        "log_n_vars": float(np.log10(nv)),
        "degree": float(c.objective.degree),
        "log_terms": float(np.log10(max(terms, 1))),
        "density": float(deg2 / quad_pairs),
        "bits": float(ir.bits if ir.problem != "P1" else 1),
        "card_ratio": float((ir.k / n) if ir.problem == "P1" else ir.lots / (n * (2**ir.bits - 1))),
        "log_cond_sigma": float(np.log10(max(ev.max(), 1e-18) / max(ev.min(), 1e-18))),
        "mean_corr": mean_corr,
        "mu_dispersion": float(np.std(np.asarray(ir.mu) / sd)),
        "log_penalty_scale": float(np.log10(max(c.penalty, 1e-18) / max(obj_scale, 1e-18))),
    })
    return f


def feature_vector(f: dict[str, float]) -> np.ndarray:
    return np.array([f[k] for k in FEATURES], dtype=float)
