"""Prometheus metrics of the API v2 and its workers (proposal section 13.2)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry(auto_describe=True)

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)

HTTP_REQUESTS = Counter("pfo_http_requests_total", "HTTP requests", ["route", "method", "code"], registry=REGISTRY)
HTTP_LATENCY = Histogram("pfo_http_request_duration_seconds", "HTTP latency", ["route", "method"], buckets=BUCKETS,
                         registry=REGISTRY)
OPTIMIZE_LATENCY = Histogram("pfo_optimize_duration_seconds", "Synchronous /v2/optimize latency by path",
                             ["path"], buckets=BUCKETS, registry=REGISTRY)
ROUTER_REQUESTS = Counter("pfo_router_requests_total", "Router requests", ["policy", "problem_class"],
                          registry=REGISTRY)
ROUTER_FALLBACK = Counter("pfo_router_fallback_total", "Requests answered by the safety net", ["problem_class"],
                          registry=REGISTRY)
ROUTER_INFEASIBLE = Counter("pfo_router_infeasible_total", "Requests without a certified feasible answer",
                            ["problem_class"], registry=REGISTRY)
SOLVER_RUNS = Counter("pfo_solver_runs_total", "Solver runs", ["solver", "status"], registry=REGISTRY)
SOLVER_SECONDS = Histogram("pfo_solver_duration_seconds", "Solver run time", ["solver"], buckets=BUCKETS,
                           registry=REGISTRY)
JOBS = Gauge("pfo_jobs", "Jobs by status", ["status"], registry=REGISTRY)
SPEND = Gauge("pfo_spend_ratio", "Spend / monthly allowance", ["provider"], registry=REGISTRY)
DRIFT = Gauge("pfo_drift", "Drift monitors (see pfo.monitoring)", ["monitor"], registry=REGISTRY)
PAPER_NAV = Gauge("pfo_paper_nav", "Paper-trading NAV", ["account"], registry=REGISTRY)
MODEL_INFO = Gauge("pfo_model_info", "Registered model per alias (value 1)", ["alias", "model"], registry=REGISTRY)


def record_router(result: dict, problem_class: str) -> None:
    ROUTER_REQUESTS.labels(result.get("policy", "?"), problem_class).inc()
    if result.get("fallback_used"):
        ROUTER_FALLBACK.labels(problem_class).inc()
    if not result.get("feasible"):
        ROUTER_INFEASIBLE.labels(problem_class).inc()
    for c in result.get("candidates", []):
        SOLVER_RUNS.labels(c["solver"], c["status"]).inc()
        SOLVER_SECONDS.labels(c["solver"]).observe((c.get("solve_ms") or 0.0) / 1e3)
