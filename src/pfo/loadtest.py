"""Load test of the API v2 against the SLOs in ``config/operations.json``.

Starts the API (uvicorn, N worker processes, an embedded job worker) unless ``--url``
points at a running deployment, then offers an open-loop Poisson stream of requests at
``target_rps`` for ``duration`` seconds (after a warm-up):

* ``optimize_mv_continuous``: synchronous mean-variance problems (N = 20 / 50 / 100);
* ``optimize_discrete_fast``: synchronous P1 / P2 problems with ``mode = fast``;
* ``job_status``: ``GET /v2/jobs/{id}`` on queued / running / finished async jobs.

SLOs checked: classical ``/v2/optimize`` p50 < 60 ms and p99 < 250 ms, job status p99 < 50 ms,
no errors.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return int(port)


def payloads(ops: dict[str, Any], seed: int = 0) -> dict[str, list[dict[str, Any]]]:
    from pfo.quantum.instances import build_instance, load_prereg, synthetic_window
    from pfo.router.problem import PortfolioProblem

    lt = ops["slo"]["load_test"]
    out: dict[str, list[dict[str, Any]]] = {"optimize_mv_continuous": [], "optimize_discrete_fast": []}
    for i, n in enumerate(lt["mv_sizes"]):
        w = synthetic_window(n, seed + i)
        mu = (0.5 * w.x.mean(0) * 21).tolist()
        sig = (np.cov(w.x.T) * 21).tolist()
        p = PortfolioProblem(name=f"lt_mv_{n}", problem_class="MV", variables="continuous", universe=w.tickers,
                             mu=mu, sigma=sig, upper=max(0.05, 2.0 / n), turnover_kappa=0.001)
        out["optimize_mv_continuous"].append({"problem": p.model_dump(mode="json")})
    cfg = load_prereg()["instances"]
    for cls, sizes in lt["discrete_sizes"].items():
        for n in sizes:
            ir = build_instance(cls, n, synthetic_window(n, seed + n), 0, cfg)
            out["optimize_discrete_fast"].append({"problem": PortfolioProblem.from_ir(ir).model_dump(mode="json"),
                                                  "sla": {"mode": "fast", "time_budget_ms": 5000}})
    return out


async def _drive(url: str, key: str, ops: dict[str, Any], duration: float, warmup: float, rate: float,
                 seed: int = 0) -> dict[str, Any]:
    import httpx

    lt = ops["slo"]["load_test"]
    bodies = payloads(ops, seed)
    mix = lt["mix"]
    kinds = list(mix)
    probs = np.array([mix[k] for k in kinds], float)
    probs /= probs.sum()
    h = {"X-API-Key": key}
    lat: dict[str, list[float]] = {k: [] for k in kinds}
    errors: dict[str, int] = {k: 0 for k in kinds}
    codes: dict[str, int] = {}
    async with httpx.AsyncClient(base_url=url, timeout=30, limits=httpx.Limits(max_connections=128)) as c:
        # a few async jobs whose status is polled during the test
        job_ids = []
        for b in bodies["optimize_discrete_fast"][:4]:
            r = await c.post("/v2/optimize", json={**b, "wait": False}, headers=h)
            job_ids.append(r.json()["job_id"])
        t_start = time.perf_counter()
        t_end = t_start + warmup + duration
        rng = np.random.default_rng(seed + 1000)
        sem = asyncio.Semaphore(int(lt.get("max_in_flight", 64)))
        tasks: list[asyncio.Task] = []

        async def one(k: str, body_i: int) -> None:
            async with sem:
                t0 = time.perf_counter()
                try:
                    if k == "job_status":
                        r = await c.get(f"/v2/jobs/{job_ids[body_i % len(job_ids)]}", headers=h)
                    else:
                        r = await c.post("/v2/optimize", json=bodies[k][body_i % len(bodies[k])], headers=h)
                    ok = r.status_code == 200
                    codes[str(r.status_code)] = codes.get(str(r.status_code), 0) + 1
                except Exception:
                    ok = False
                    codes["exception"] = codes.get("exception", 0) + 1
                dt = (time.perf_counter() - t0) * 1e3
                if t0 - t_start >= warmup:
                    lat[k].append(dt)
                    errors[k] += int(not ok)

        # open loop: Poisson arrivals at the target rate, independent of response times
        next_t = time.perf_counter()
        while next_t < t_end:
            await asyncio.sleep(max(0.0, next_t - time.perf_counter()))
            k = kinds[int(rng.choice(len(kinds), p=probs))]
            tasks.append(asyncio.create_task(one(k, int(rng.integers(1 << 30)))))
            next_t += float(rng.exponential(1.0 / rate))
        await asyncio.gather(*tasks)
    res: dict[str, Any] = {"duration_s": duration, "warmup_s": warmup, "target_rps": rate, "codes": codes,
                           "by_kind": {}}
    for k in kinds:
        a = np.array(lat[k]) if lat[k] else np.array([np.nan])
        res["by_kind"][k] = {"n": len(lat[k]), "errors": errors[k], "p50_ms": float(np.nanpercentile(a, 50)),
                             "p95_ms": float(np.nanpercentile(a, 95)), "p99_ms": float(np.nanpercentile(a, 99)),
                             "max_ms": float(np.nanmax(a)), "rps": len(lat[k]) / duration}
    classical = np.array(lat["optimize_mv_continuous"] + lat["optimize_discrete_fast"]) if kinds else np.array([])
    slo = ops["slo"]
    total = sum(len(v) for v in lat.values())
    n_err = sum(errors.values())
    res["classical_optimize"] = {"n": int(len(classical)), "p50_ms": float(np.percentile(classical, 50)),
                                 "p99_ms": float(np.percentile(classical, 99))}
    res["checks"] = {
        "classical_p50": res["classical_optimize"]["p50_ms"] < slo["classical_optimize_p50_ms"],
        "classical_p99": res["classical_optimize"]["p99_ms"] < slo["classical_optimize_p99_ms"],
        "job_status_p99": res["by_kind"]["job_status"]["p99_ms"] < slo["job_status_p99_ms"],
        "errors": n_err / max(total, 1) <= slo["error_rate_max"],
    }
    res["throughput_rps"] = total / duration
    res["error_rate"] = n_err / max(total, 1)
    res["passed"] = all(res["checks"].values())
    return res


def start_server(port: int, workers: int, env_extra: dict[str, str]) -> subprocess.Popen:
    env = {**os.environ, **env_extra}
    if os.name == "nt" and workers > 1:  # uvicorn cannot share one socket between processes on Windows
        workers = 1
    cmd = [sys.executable, "-m", "uvicorn", "pfo.api.app:app_factory", "--factory", "--host", "127.0.0.1",
           "--port", str(port), "--workers", str(workers), "--log-level", "warning", "--no-access-log"]
    return subprocess.Popen(cmd, env=env, cwd=str(ROOT))


def wait_ready(url: str, timeout: float = 120.0) -> None:
    import httpx

    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(f"{url}/ready", timeout=5).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"API at {url} not ready after {timeout:.0f}s")


def run_load_test(ops: dict[str, Any], url: str | None = None, key: str | None = None, workers: int = 4,
                  duration: float | None = None, rate: float | None = None, seed: int = 0) -> dict[str, Any]:
    lt = ops["slo"]["load_test"]
    duration = duration or lt["duration_s"]
    rate = rate or lt["target_rps"]
    proc = None
    tmp = tempfile.mkdtemp(prefix="pfo-load-")
    if url is None:
        key = key or "load-test-key"
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        proc = start_server(port, workers, {"API_KEY": key, "PFO_JOB_DB": str(Path(tmp) / "jobs.sqlite"),
                                            "PFO_REGISTRY": str(Path(tmp) / "registry"), "PFO_EMBEDDED_WORKERS": "1",
                                            "PFO_ROUTER_THREADS": "2", "OMP_NUM_THREADS": "1",
                                            "PFO_RATE_LIMIT_RPS": "100000", "PFO_RATE_LIMIT_BURST": "100000",
                                            "MLFLOW_DISABLE_AGENT_HINT": "1"})
    try:
        wait_ready(url)
        res = asyncio.run(_drive(url, key or os.environ.get("API_KEY", ""), ops, duration, lt["warmup_s"],
                                 rate, seed))
        res["target"] = url
        res["server_workers"] = (1 if os.name == "nt" else workers) if proc else None
        return res
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:  # pragma: no cover
                proc.kill()


def main() -> int:  # pragma: no cover - CLI
    from pfo.monitoring.alerts import load_ops

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None, help="existing deployment (default: start a local server)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--rate", type=float, default=None, help="offered load, requests per second")
    ap.add_argument("--out", default="reports/phase6/loadtest.json")
    a = ap.parse_args()
    res = run_load_test(load_ops(), a.url, os.getenv("API_KEY"), a.workers, a.duration, a.rate)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"classical_optimize": res["classical_optimize"], "job_status": res["by_kind"]["job_status"],
                      "checks": res["checks"], "passed": res["passed"]}, indent=2))
    return 0 if res["passed"] else 1
