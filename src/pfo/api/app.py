"""API v2 (proposal section 10.5 and 13.1).

    POST /v2/optimize         problem or problem_ref; solver = auto | <name>; 200 sync or 202 + job id
    GET  /v2/jobs/{id}        status, result, provenance
    GET  /v2/solvers          adapters, capabilities, availability, breaker state, selector version
    GET  /v2/leaderboard      Phase 4 benchmark by class and solver
    POST /v2/allocate         as-of date -> data -> registered strategy -> certified weights
    GET  /v2/registry         aliases, models, audit trail (tail)
    GET  /v2/router/decisions recent router decisions (dashboard)
    GET  /health /ready /metrics

The API never trains (ADR-03). Synchronous requests (time budget <= 10 s, continuous
problems, ``mode = fast``) run in the request thread; everything else is queued for the worker processes (``pfo-worker``).
``PFO_EMBEDDED_WORKERS=N`` starts N worker threads inside the API for a one-process
development set-up. Auth: hashed API keys + per-key rate limit (``pfo.api.auth``).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from pfo.api import metrics as M
from pfo.api.auth import Authenticator
from pfo.api.core import (
    ROOT,
    SYNC_LIMIT_MS,
    Services,
    clean,
    is_classical,
    pool_for,
    resolve_problem,
    run_job,
)
from pfo.api.jobs import JobStore, run_worker
from pfo.router.problem import SLA, PortfolioProblem


class OptimizeRequest(BaseModel):
    problem: PortfolioProblem | None = None
    problem_ref: str | None = None
    solver: str = "auto"
    sla: SLA | None = None
    wait: bool | None = None


class AllocateRequest(BaseModel):
    universe: Literal["A", "B", "C"] = "B"
    as_of: date | None = None
    model: str = Field("champion", description="registry alias or model version")
    wait: bool = True


def _ops() -> dict[str, Any]:
    return json.loads((ROOT / "config" / "operations.json").read_text(encoding="utf-8"))


def create_app(services: Services | None = None, store: JobStore | None = None,
               embedded_workers: int | None = None) -> FastAPI:
    ops = _ops()
    svc = services or Services()
    jobs = store or JobStore(os.getenv("PFO_JOB_DB", str(ROOT / "artifacts" / "jobs.sqlite")))
    auth = Authenticator(float(os.getenv("PFO_RATE_LIMIT_RPS", ops["rate_limit"]["requests_per_second"])),
                         float(os.getenv("PFO_RATE_LIMIT_BURST", ops["rate_limit"]["burst"])))
    n_embedded = int(os.getenv("PFO_EMBEDDED_WORKERS", "0")) if embedded_workers is None else embedded_workers
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        threads = []
        for i in range(n_embedded):
            for pool in ("cpu", "quantum") if i == 0 else ("cpu",):
                th = threading.Thread(target=run_worker, daemon=True, name=f"worker-{pool}-{i}",
                                      args=(jobs, pool, lambda j: run_job(svc, j.kind, j.payload)),
                                      kwargs={"name": f"embedded-{pool}-{i}", "stop": stop})
                th.start()
                threads.append(th)
        yield
        stop.set()

    app = FastAPI(title="pfo API", version="2.0.0", lifespan=lifespan)
    app.state.services, app.state.jobs = svc, jobs
    faults_enabled = os.getenv("PFO_ENABLE_FAULTS") == "1"  # alert drills only; never set in production
    faults: dict[str, Any] = {"latency_ms": 0.0, "error_rate": 0.0, "fail_solvers": []}
    fault_rng = __import__("random").Random(0)

    @app.middleware("http")
    async def _metrics(request: Request, call_next: Any) -> Response:
        t0 = time.perf_counter()
        code = 500
        try:
            if faults_enabled and request.url.path.startswith("/v2/optimize"):
                if faults["latency_ms"]:
                    await __import__("asyncio").sleep(faults["latency_ms"] / 1e3)
                if faults["error_rate"] and fault_rng.random() < faults["error_rate"]:
                    code = 503
                    return JSONResponse({"detail": "injected fault (alert drill)"}, status_code=503)
            resp = await call_next(request)
            code = resp.status_code
            return resp
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            dt = time.perf_counter() - t0
            M.HTTP_REQUESTS.labels(path, request.method, str(code)).inc()
            M.HTTP_LATENCY.labels(path, request.method).observe(dt)
            opt_path = getattr(request.state, "optimize_path", None)
            if opt_path is not None:  # end-to-end latency of a synchronous solve (the SLO metric)
                M.OPTIMIZE_LATENCY.labels(opt_path).observe(dt)

    if faults_enabled:
        @app.post("/internal/faults", dependencies=[Depends(auth)])
        def set_faults(body: dict[str, Any]) -> dict[str, Any]:
            faults.update({k: v for k, v in body.items() if k in faults})
            svc.router.injected_failures = set(faults["fail_solvers"])
            return faults

    # ------------------------------------------------------------------ probes
    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        return {"ready": True, **svc.ready(), "jobs": jobs.counts()}

    @app.get("/metrics")
    def metrics() -> Response:
        for k, v in jobs.counts().items():
            M.JOBS.labels(k).set(v)
        _export_monitors(svc)
        return Response(generate_latest(M.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    # ------------------------------------------------------------------ optimize / jobs
    @app.post("/v2/optimize", dependencies=[Depends(auth)])
    def optimize(request: Request, req: OptimizeRequest, idempotency_key: str | None = Header(None)) -> JSONResponse:
        if req.problem is None and not req.problem_ref:
            raise HTTPException(422, "give problem or problem_ref")
        if req.solver != "auto" and req.solver not in svc.router.adapters:
            raise HTTPException(422, f"unknown solver {req.solver!r}; see GET /v2/solvers")
        payload = req.model_dump(mode="json", exclude={"wait"})
        try:  # validate references before anything is queued
            problem = resolve_problem(svc, payload)
        except LookupError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        sla = problem.sla
        budget = sla.time_budget_ms
        pool = pool_for(svc, payload)
        fast_path = sla.mode == "fast" or not problem.discrete
        sync = req.wait if req.wait is not None else (pool == "cpu" and (budget <= SYNC_LIMIT_MS or fast_path))
        if not sync:
            job, created = jobs.enqueue("optimize", payload, pool, idempotency_key)
            return JSONResponse({"job_id": job.id, "status": job.status, "eta_ms": budget,
                                 "idempotent_replay": not created}, status_code=202)
        job, created = jobs.enqueue("optimize", payload, pool, idempotency_key, status="running")
        if not created:  # replay of an idempotent request
            return JSONResponse(job.public(), status_code=200 if job.status == "done" else 202)
        status, result, error = run_job(svc, "optimize", payload)
        jobs.finish(job.id, status, result, error)
        if status == "done" and result is not None:
            request.state.optimize_path = "classical" if is_classical(svc, result) else "quantum_sim"
        out = {"job_id": job.id, "status": status, "result": result, "error": error}
        code = 200 if status == "done" else 404 if error and "problem_ref" in error else 422 if status == "rejected" else 500
        return JSONResponse(clean(out), status_code=code)

    @app.get("/v2/jobs/{job_id}", dependencies=[Depends(auth)])
    async def get_job(job_id: str) -> dict[str, Any]:  # one indexed SQLite read: served on the event loop
        j = jobs.get(job_id)
        if j is None:
            raise HTTPException(404, "unknown job")
        return j.public()

    @app.post("/v2/pipeline/{name}", dependencies=[Depends(auth)], status_code=202)
    def pipeline(name: Literal["daily", "retrain", "benchmark"], body: dict[str, Any] | None = None,
                 idempotency_key: str | None = Header(None)) -> dict[str, Any]:
        """Enqueue an operational pipeline for the workers (Airflow calls this; no ML code in Airflow)."""
        job, created = jobs.enqueue(f"pipeline_{name}", body or {}, "cpu", idempotency_key)
        return {"job_id": job.id, "status": job.status, "idempotent_replay": not created}

    # ------------------------------------------------------------------ allocate
    @app.post("/v2/allocate", dependencies=[Depends(auth)])
    def allocate(req: AllocateRequest, idempotency_key: str | None = Header(None)) -> JSONResponse:
        payload = req.model_dump(mode="json", exclude={"wait"})
        if not req.wait:
            job, created = jobs.enqueue("allocate", payload, "cpu", idempotency_key)
            return JSONResponse({"job_id": job.id, "status": job.status, "idempotent_replay": not created},
                                status_code=202)
        try:
            svc.curated(req.universe)
        except FileNotFoundError as e:
            raise HTTPException(503, f"curated data for universe {req.universe} not found; run pfo-curate") from e
        job, _ = jobs.enqueue("allocate", payload, "cpu", idempotency_key, status="running")
        status, result, error = run_job(svc, "allocate", payload)
        jobs.finish(job.id, status, result, error)
        code = 200 if status == "done" else 422 if status == "rejected" else 500
        return JSONResponse(clean({"job_id": job.id, "status": status, "result": result, "error": error}),
                            status_code=code)

    # ------------------------------------------------------------------ catalogue
    @app.get("/v2/solvers", dependencies=[Depends(auth)])
    def solvers() -> dict[str, Any]:
        r = svc.router
        out = []
        for name, a in r.adapters.items():
            cap = a.capabilities()
            out.append({"name": name, "kind": cap.kind, "classes": list(cap.classes), "max_vars": cap.max_vars,
                        "max_degree": cap.max_degree, "sync": cap.sync, "available": cap.available(),
                        "credential_env": cap.credential_env, "breaker_open": name in r.breaker.opened})
        return {"solvers": out, "selector": r.selector.version if r.selector else None,
                "selector_meta": clean(r.selector.meta) if r.selector else None}

    @app.get("/v2/leaderboard", dependencies=[Depends(auth)])
    def leaderboard(problem_class: Literal["P1", "P2", "P3", "P4"] | None = None) -> dict[str, Any]:
        f = Path(os.getenv("PFO_LEADERBOARD", ROOT / "runlog/phase4/artifacts/real/summary.json"))
        if not f.exists():
            raise HTTPException(404, "no benchmark summary found")
        rows = json.loads(f.read_text(encoding="utf-8"))["statistics"]["by_class"]
        if problem_class:
            rows = [r for r in rows if r["problem"] == problem_class]
        return {"rows": clean(rows)}

    @app.get("/v2/registry", dependencies=[Depends(auth)])
    def registry(audit_tail: int = 20) -> dict[str, Any]:
        reg = svc.registry
        models = {k: {kk: v[kk] for kk in ("name", "spec", "status", "created")} for k, v in reg.models().items()}
        return {"aliases": reg.aliases(), "models": models, "audit": reg.audit_log()[-audit_tail:],
                "audit_chain_valid": reg.verify_audit()}

    @app.get("/v2/router/decisions", dependencies=[Depends(auth)])
    def decisions(limit: int = 50) -> dict[str, Any]:
        out = []
        for j in jobs.recent(min(limit, 500), kind="optimize"):
            r = j.result or {}
            out.append({"job_id": j.id, "status": j.status, "created": j.created, "problem": r.get("problem"),
                        "problem_class": r.get("problem_class"), "policy": r.get("policy"),
                        "chosen": r.get("chosen_solver"), "objective": r.get("objective"),
                        "fallback": r.get("fallback_used"), "decision": (r.get("decision") or [])[:3],
                        "total_ms": (r.get("timings_ms") or {}).get("total")})
        return {"decisions": out}

    return app


def _export_monitors(svc: Services) -> None:
    """Drift gauges from the daily pipeline's snapshot; spend ratios from the router's budget guard."""
    from pfo.pipeline import SNAPSHOT

    try:
        snap = json.loads(Path(SNAPSHOT).read_text(encoding="utf-8"))
        w = snap.get("worst", {})
        for k in ("psi_features_over_threshold", "ic_negative_weeks"):
            if k in w:
                M.DRIFT.labels(k).set(float(w[k]))
        for u, v in snap.get("universes", {}).items():
            if v.get("paper_nav") is not None:
                M.PAPER_NAV.labels(u).set(float(v["paper_nav"]))
            if v.get("paper_sharpe_63d") is not None and "paper_sharpe_63d_floor" in v:
                M.DRIFT.labels("paper_sharpe_63d_minus_floor").set(float(v["paper_sharpe_63d"]) -
                                                                  float(v["paper_sharpe_63d_floor"]))
    except (FileNotFoundError, ValueError):
        pass
    b = svc.router.budget
    for prov, lim in b.limit.items():
        if lim > 0:
            M.SPEND.labels(prov).set(b.spent.get(prov, 0.0) / lim)
    for alias, model in svc.registry.aliases().items():
        M.MODEL_INFO.labels(alias, model).set(1)


def worker_main() -> None:  # pragma: no cover - CLI
    import argparse

    from loguru import logger

    ap = argparse.ArgumentParser(description="pfo job worker (separate process; never inside the API)")
    ap.add_argument("--pool", default="cpu", choices=["cpu", "quantum"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    svc = Services()
    store = JobStore(os.getenv("PFO_JOB_DB", str(ROOT / "artifacts" / "jobs.sqlite")))
    logger.info(f"worker {a.name or a.pool} polling pool {a.pool!r} on {store.path}")
    run_worker(store, a.pool, lambda j: run_job(svc, j.kind, j.payload), name=a.name)


def serve_main() -> None:  # pragma: no cover - CLI
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="pfo API v2")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=1, help="uvicorn worker processes")
    a = ap.parse_args()
    workers = 1 if os.name == "nt" else a.workers  # uvicorn cannot share a socket between processes on Windows
    uvicorn.run("pfo.api.app:app_factory", host=a.host, port=a.port, workers=workers, factory=True)


def app_factory() -> FastAPI:
    return create_app()
