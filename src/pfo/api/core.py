"""Request handling shared by the API process (sync path) and the worker processes (async jobs).

One code path for both: ``run_job(kind, payload)`` returns (status, result, error).
Strategies are resolved through the registry (``Registry.resolve``); curated data
("risk cache") is loaded once per process.
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from pfo.api import metrics as M
from pfo.mlops.registry import Registry
from pfo.mlops.specs import build_strategy
from pfo.router.certificate import certify_weights
from pfo.router.problem import SLA, PortfolioProblem
from pfo.router.router import Router
from pfo.strategies.base import History

ROOT = Path(__file__).resolve().parents[3]
SYNC_LIMIT_MS = 10_000
CLASSICAL_KINDS = ("exact", "heuristic", "convex", "quantum_inspired")


def clean(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.floating):
        return clean(float(o))
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    return o


def _first_existing(*paths: str | Path | None) -> Path | None:
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None


class Services:
    """Process-wide singletons: router (with the trained selector), registry, curated data cache."""

    def __init__(self, router: Router | None = None, registry: Registry | None = None,
                 curated_root: Path | None = None, instance_dir: Path | None = None) -> None:
        self._router = router
        self.registry = registry or Registry(os.getenv("PFO_REGISTRY", ROOT / "artifacts" / "registry"))
        if not self.registry.aliases().get("champion"):  # Phase 3: nothing beat 1/N -> 1/N is the champion
            m = self.registry.register("equal_weight", {"strategy": "equal_weight"},
                                       {"source": "Phase 3: no strategy beat 1/N after DSR / SPA"}, actor="bootstrap")
            self.registry.set_alias("champion", m, actor="bootstrap", reason="initial champion")
        self.curated_root = curated_root or Path(os.getenv("PFO_CURATED", ROOT / "data" / "curated"))
        self.instance_dir = instance_dir or _first_existing(os.getenv("PFO_INSTANCE_DIR"),
                                                            ROOT / "runlog/phase4/artifacts/real/instances")
        self._data: dict[str, Any] = {}
        self._lock = threading.Lock()

    @property
    def router(self) -> Router:
        if self._router is None:
            with self._lock:
                if self._router is None:
                    from pfo.router.selector import Selector

                    p = _first_existing(os.getenv("PFO_ROUTER_SELECTOR"), ROOT / "reports/phase5/real/selector.joblib",
                                        ROOT / "runlog/phase5/artifacts/real/selector.joblib")
                    sel = Selector.load(p) if p else None
                    self._router = Router(selector=sel, single_best=sel.meta.get("single_best", "sa") if sel else "sa",
                                          max_workers=int(os.getenv("PFO_ROUTER_THREADS", "4")))
        return self._router

    def curated(self, universe: str) -> Any:
        with self._lock:
            if universe not in self._data:
                from pfo.data.curate import load_curated

                self._data[universe] = load_curated(universe, self.curated_root)
            return self._data[universe]

    def ready(self) -> dict[str, Any]:
        r = self.router
        return {"selector": r.selector.version if r.selector else None, "adapters": len(r.adapters),
                "champion": self.registry.aliases().get("champion"),
                "risk_cache": sorted(self._data), "instance_library": str(self.instance_dir) if self.instance_dir else None}


# ---------------------------------------------------------------------- optimize
def resolve_problem(svc: Services, payload: dict[str, Any]) -> PortfolioProblem:
    if payload.get("problem") is not None:
        p = PortfolioProblem.model_validate(payload["problem"])
    elif payload.get("problem_ref"):
        from pfo.quantum.ir import PortfolioIR

        ref = str(payload["problem_ref"])
        if not svc.instance_dir or any(c in ref for c in "/\\:") or ref.startswith("."):
            raise LookupError(f"unknown problem_ref {ref!r}")
        f = svc.instance_dir / f"{ref}.npz"
        if not f.exists():
            raise LookupError(f"unknown problem_ref {ref!r}")
        p = PortfolioProblem.from_ir(PortfolioIR.load(f))
    else:
        raise ValueError("give problem or problem_ref")
    if payload.get("sla") is not None:
        p = p.model_copy(update={"sla": SLA.model_validate(payload["sla"])})
    return p


def is_classical(svc: Services, result: dict[str, Any]) -> bool:
    kinds = {svc.router.adapters[c["solver"]].capabilities().kind for c in result.get("candidates", [])
             if c["solver"] in svc.router.adapters}
    return kinds <= set(CLASSICAL_KINDS)


def run_optimize(svc: Services, payload: dict[str, Any]) -> dict[str, Any]:
    p = resolve_problem(svc, payload)
    solver = payload.get("solver", "auto")
    r = svc.router
    policy = None if solver == "auto" else "pinned"
    if policy is None and p.sla.mode == "learned" and r.selector is None and p.discrete:
        policy = "race"
    res = r.solve(p, policy=policy, solver=None if solver == "auto" else solver)
    out = clean(res.to_dict())
    out["problem_class"] = p.problem_class
    M.record_router(out, p.problem_class)
    return out


# ---------------------------------------------------------------------- allocate
def run_allocate(svc: Services, payload: dict[str, Any]) -> dict[str, Any]:
    """as-of date -> data (rows <= as-of) -> registered strategy -> certified weights."""
    t0 = time.perf_counter()
    uni = payload.get("universe", "B")
    d = svc.curated(uni)
    dates = d.dates
    as_of = payload.get("as_of")
    t = len(dates) - 1 if not as_of else int(dates.searchsorted(np.datetime64(str(as_of)), side="right")) - 1
    if t < 252:
        raise ValueError(f"as_of {as_of} has less than one year of history")
    alias = payload.get("model", "champion")
    model, meta = svc.registry.resolve(alias)
    strat = build_strategy(meta["spec"])
    elig = d.eligible.reindex_like(d.close).fillna(False).to_numpy(bool)[t]
    r = d.returns.to_numpy(float)[: t + 1]
    w = np.clip(np.nan_to_num(np.asarray(strat.decide(History(t=t, returns=r, features_now=None,
                                                              prev_weights=np.zeros(r.shape[1]), date=dates[t],
                                                              eligible=elig)), float)), 0, None)
    w[~elig] = 0.0
    if w.sum() > 0:
        w = w / w.sum()
    names = list(d.close.columns)
    idx = np.flatnonzero(w > 0)
    # certificate on the invested sub-universe: budget and long-only bounds, objective = MV with LW risk
    from sklearn.covariance import LedoitWolf

    win = r[-252:][:, idx]
    ok = np.isfinite(win).all(axis=0)
    cov = LedoitWolf().fit(np.nan_to_num(win)).covariance_ * 21 if len(idx) > 1 else np.eye(len(idx))
    prob = PortfolioProblem(name=f"allocate_{uni}_{dates[t].date()}", problem_class="MV", variables="continuous",
                            universe=[names[i] for i in idx], mu=[0.0] * len(idx), sigma=cov.tolist(), upper=1.0)
    cert = certify_weights(prob, w[idx])
    return {"universe": uni, "as_of": str(dates[t].date()), "model": model, "alias": alias, "spec": meta["spec"],
            "weights": {names[i]: round(float(w[i]), 6) for i in idx}, "n_names": int(len(idx)),
            "certificate": {"feasible": cert.feasible, "reason": cert.reason,
                            "variance_21d": float(cert.objective * 2 / prob.risk_aversion) if cert.feasible else None,
                            "complete_history_share": float(ok.mean()) if len(ok) else 0.0},
            "provenance": {"data_last_date": str(dates[-1].date()), "rows_used": int(t + 1),
                           "registry_model": model, "data_manifest": d.card.get("manifest_sha256", "")},
            "timings_ms": {"total": (time.perf_counter() - t0) * 1e3}}


def run_job(svc: Services, kind: str, payload: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    try:
        if kind == "optimize":
            return "done", run_optimize(svc, payload), None
        if kind == "allocate":
            return "done", run_allocate(svc, payload), None
        if kind.startswith("pipeline_"):
            from pfo import pipeline as P

            name = kind.removeprefix("pipeline_")
            unis = payload.get("universes", ["A", "B"])
            if name == "daily":
                return "done", clean(P.daily(unis, refresh=payload.get("refresh", True))), None
            if name == "retrain":
                return "done", clean(P.retrain(unis)), None
            if name == "benchmark":
                return "done", clean(P.benchmark()), None
        return "rejected", None, f"unknown job kind {kind!r}"
    except (ValueError, LookupError, KeyError) as e:
        return "rejected", None, str(e)
    except Exception as e:  # recorded on the job; the process keeps serving
        return "failed", None, f"{type(e).__name__}: {e}"


def pool_for(svc: Services, payload: dict[str, Any]) -> str:
    solver = payload.get("solver", "auto")
    if solver != "auto" and solver in svc.router.adapters:
        kind = svc.router.adapters[solver].capabilities().kind
        return "quantum" if kind in ("hardware", "gate_model_sim") else "cpu"
    return "cpu"
