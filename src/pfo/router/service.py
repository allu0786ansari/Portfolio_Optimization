"""Solver Router service (proposal section 10.5, the router endpoints of API v2).

    POST /v2/optimize        problem (inline IR) or problem_ref; solver = auto | <name>; 200 sync or 202 + job id
    GET  /v2/jobs/{job_id}   status and the certified result with provenance
    GET  /v2/solvers         adapters, capabilities, availability, breaker state, selector version
    GET  /v2/leaderboard     Phase 4 benchmark results by class and solver
    GET  /health, /ready

Run: ``pfo-router-serve`` (uvicorn, port 8010). Auth: ``X-API-Key`` must equal the ``API_KEY``
environment variable (no default: unset -> 503). Phase 6 folds these routes into the full API v2.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from pfo.router.problem import SLA, PortfolioProblem
from pfo.router.router import Router

ROOT = Path(__file__).resolve().parents[3]
SYNC_LIMIT_MS = 10_000
_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_key(key: str | None = Security(_key_header)) -> str:
    expected = os.getenv("API_KEY")
    if not expected:
        raise HTTPException(503, "Server API_KEY is not configured.")
    if key is None or not hmac.compare_digest(key, expected):
        raise HTTPException(401, "Invalid or missing API key. Pass X-API-Key header.")
    return key


class OptimizeRequest(BaseModel):
    problem: PortfolioProblem | None = None
    problem_ref: str | None = None
    solver: str = "auto"
    sla: SLA | None = None
    wait: bool | None = None  # force sync (True) or async (False); default by time budget


def _clean(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    return o


def _first_existing(*paths: str | Path | None) -> Path | None:
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None


def load_selector() -> Any:
    from pfo.router.selector import Selector

    p = _first_existing(os.getenv("PFO_ROUTER_SELECTOR"), ROOT / "reports/phase5/real/selector.joblib",
                        ROOT / "runlog/phase5/artifacts/real/selector.joblib")
    return Selector.load(p) if p else None


def create_app(router: Router | None = None, instance_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="pfo Solver Router", version="2.0.0-phase5")
    state: dict[str, Any] = {"router": router, "jobs": {}, "lock": threading.Lock(),
                             "pool": ThreadPoolExecutor(max_workers=int(os.getenv("PFO_ROUTER_WORKERS", "2")))}
    inst_dir = instance_dir or _first_existing(os.getenv("PFO_INSTANCE_DIR"), ROOT / "runlog/phase4/artifacts/real/instances")

    def get_router() -> Router:
        if state["router"] is None:
            sel = load_selector()
            state["router"] = Router(selector=sel, single_best=(sel.meta.get("single_best", "sa") if sel else "sa"))
        return state["router"]

    def resolve(req: OptimizeRequest) -> PortfolioProblem:
        if req.problem is not None:
            p = req.problem
        elif req.problem_ref:
            from pfo.quantum.ir import PortfolioIR

            f = (inst_dir / f"{req.problem_ref}.npz") if inst_dir else None
            if f is None or not f.exists() or "/" in req.problem_ref or "\\" in req.problem_ref:
                raise HTTPException(404, f"unknown problem_ref {req.problem_ref!r}")
            p = PortfolioProblem.from_ir(PortfolioIR.load(f))
        else:
            raise HTTPException(422, "give problem or problem_ref")
        if req.sla is not None:
            p = p.model_copy(update={"sla": req.sla})
        return p

    def execute(job_id: str, p: PortfolioProblem, solver: str) -> None:
        job = state["jobs"][job_id]
        job["status"] = "running"
        try:
            r = get_router()
            policy = None if solver == "auto" else "pinned"
            if policy is None and p.sla.mode in ("learned",) and r.selector is None:
                policy = "race"  # no trained selector deployed yet
            res = r.solve(p, policy=policy, solver=None if solver == "auto" else solver)
            job.update(status="done", result=_clean(res.to_dict()), finished=time.time())
        except ValueError as e:
            job.update(status="rejected", error=str(e), finished=time.time())
        except Exception as e:  # pragma: no cover - surfaced to the caller
            job.update(status="failed", error=f"{type(e).__name__}: {e}", finished=time.time())

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        r = get_router()
        return {"ready": True, "selector": r.selector.version if r.selector else None, "adapters": len(r.adapters)}

    @app.post("/v2/optimize", dependencies=[Depends(require_key)])
    def optimize(req: OptimizeRequest) -> JSONResponse:
        p = resolve(req)
        r = get_router()
        if req.solver != "auto" and req.solver not in r.adapters:
            raise HTTPException(422, f"unknown solver {req.solver!r}; see GET /v2/solvers")
        job_id = "j_" + uuid.uuid4().hex[:10]
        with state["lock"]:
            state["jobs"][job_id] = {"job_id": job_id, "status": "queued", "problem": p.name, "created": time.time()}
        sync = req.wait if req.wait is not None else p.sla.time_budget_ms <= SYNC_LIMIT_MS
        if sync:
            execute(job_id, p, req.solver)
            job = state["jobs"][job_id]
            code = 200 if job["status"] == "done" else 422 if job["status"] == "rejected" else 500
            return JSONResponse(job, status_code=code)
        state["pool"].submit(execute, job_id, p, req.solver)
        return JSONResponse({"job_id": job_id, "status": "queued", "eta_ms": p.sla.time_budget_ms}, status_code=202)

    @app.get("/v2/jobs/{job_id}", dependencies=[Depends(require_key)])
    def job(job_id: str) -> dict[str, Any]:
        j = state["jobs"].get(job_id)
        if j is None:
            raise HTTPException(404, "unknown job")
        return j

    @app.get("/v2/solvers", dependencies=[Depends(require_key)])
    def solvers() -> dict[str, Any]:
        r = get_router()
        out = []
        for name, a in r.adapters.items():
            cap = a.capabilities()
            out.append({"name": name, "kind": cap.kind, "classes": list(cap.classes), "max_vars": cap.max_vars,
                        "max_degree": cap.max_degree, "sync": cap.sync, "available": cap.available(),
                        "credential_env": cap.credential_env, "breaker_open": name in r.breaker.opened})
        return {"solvers": out, "selector": r.selector.version if r.selector else None,
                "selector_meta": _clean(r.selector.meta) if r.selector else None}

    @app.get("/v2/leaderboard", dependencies=[Depends(require_key)])
    def leaderboard(problem_class: Literal["P1", "P2", "P3", "P4"] | None = None) -> dict[str, Any]:
        f = _first_existing(os.getenv("PFO_LEADERBOARD"), ROOT / "runlog/phase4/artifacts/real/summary.json")
        if f is None:
            raise HTTPException(404, "no benchmark summary found")
        rows = json.loads(f.read_text(encoding="utf-8"))["statistics"]["by_class"]
        if problem_class:
            rows = [r for r in rows if r["problem"] == problem_class]
        return {"source": str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f), "rows": _clean(rows)}

    return app


def main() -> None:  # pragma: no cover - CLI
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Run the Solver Router service")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    a = ap.parse_args()
    uvicorn.run(create_app(), host=a.host, port=a.port)
