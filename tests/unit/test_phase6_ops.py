"""Phase 6: API v2, job queue, auth, registry / promotion, paper trading, monitors, alert rules, drills."""

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("dimod")
pytest.importorskip("pyscipopt")

from pfo.api.auth import TokenBucket, digest  # noqa: E402
from pfo.api.jobs import JobStore, run_worker  # noqa: E402
from pfo.mlops.promotion import GateResult, Promoter, sharpe_diff_pvalue, statistical_gate  # noqa: E402
from pfo.mlops.registry import Registry  # noqa: E402
from pfo.monitoring import drift as D  # noqa: E402
from pfo.monitoring.alerts import AlertEngine, default_rules, load_ops  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OPS = load_ops()


# ---------------------------------------------------------------------- jobs
def test_job_store_idempotency_claim_and_stale_requeue(tmp_path):
    s = JobStore(tmp_path / "j.sqlite", stale_after_s=0.2)
    a, created = s.enqueue("optimize", {"x": 1}, idempotency_key="k1")
    b, created2 = s.enqueue("optimize", {"x": 2}, idempotency_key="k1")
    assert created and not created2 and a.id == b.id and b.payload == {"x": 1}
    s.enqueue("optimize", {"q": 1}, pool="quantum")
    j = s.claim("cpu", "w1")
    assert j.id == a.id and j.status == "running" and s.claim("cpu", "w2") is None
    time.sleep(0.3)  # worker w1 died: the job is re-queued and claimed again
    j2 = s.claim("cpu", "w2")
    assert j2.id == a.id and j2.attempts == 2
    s.finish(j2.id, "done", {"ok": True})
    assert s.get(a.id).public()["result"] == {"ok": True}
    assert s.counts() == {"done": 1, "queued": 1}


def test_worker_processes_concurrently_without_double_claims(tmp_path):
    s = JobStore(tmp_path / "j.sqlite")
    ids = [s.enqueue("echo", {"i": i})[0].id for i in range(40)]
    stop = threading.Event()
    seen: list[str] = []
    lock = threading.Lock()

    def handler(job):
        with lock:
            seen.append(job.id)
        return "done", {"i": job.payload["i"]}, None

    ths = [threading.Thread(target=run_worker, args=(JobStore(s.path), "cpu", handler),
                            kwargs={"stop": stop, "poll_s": 0.01}) for _ in range(4)]
    for t in ths:
        t.start()
    for _ in range(300):
        if s.counts().get("done", 0) == 40:
            break
        time.sleep(0.02)
    stop.set()
    for t in ths:
        t.join()
    assert sorted(seen) == sorted(ids)  # every job exactly once


# ---------------------------------------------------------------------- auth
def test_token_bucket():
    b = TokenBucket(rate=1.0, burst=3.0)
    assert [b.allow("k") for _ in range(4)] == [True, True, True, False]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from pfo.api.app import create_app
    from pfo.api.core import Services
    from pfo.router.adapters import default_adapters
    from pfo.router.router import Router

    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("PFO_API_KEYS", f"ops:{digest('secret-ops')}")
    monkeypatch.setenv("PFO_MONITOR_SNAPSHOT", str(tmp_path / "snap.json"))
    ads = [a for a in default_adapters(5.0, include_hardware=False) if a.name in ("scip", "sa", "clarabel_qp")]
    svc = Services(Router(ads, max_workers=2), Registry(tmp_path / "reg"))
    app = create_app(svc, JobStore(tmp_path / "jobs.sqlite"), embedded_workers=1)
    with TestClient(app) as c:
        yield c


H = {"X-API-Key": "secret-ops"}


def _mv(n=20):
    from pfo.quantum.instances import synthetic_window
    from pfo.router.problem import PortfolioProblem

    w = synthetic_window(n, 1)
    return PortfolioProblem(name="mv", problem_class="MV", variables="continuous", universe=w.tickers,
                            mu=(w.x.mean(0) * 21).tolist(), sigma=(np.cov(w.x.T) * 21).tolist(), upper=0.2)


def test_api_auth_hashed_keys_and_probes(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready").json()
    assert r["ready"] and r["champion"] == "equal_weight@v1"  # bootstrap champion (Phase 3: 1/N)
    assert client.get("/v2/solvers").status_code == 401
    assert client.get("/v2/solvers", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v2/solvers", headers=H).status_code == 200
    m = client.get("/metrics").text
    assert "pfo_http_requests_total" in m and 'pfo_model_info{alias="champion",model="equal_weight@v1"} 1.0' in m


def test_api_sync_classical_async_jobs_idempotency(client):
    from pfo.quantum.instances import build_instance, load_prereg, synthetic_window
    from pfo.router.problem import PortfolioProblem

    r = client.post("/v2/optimize", json={"problem": _mv().model_dump(mode="json")}, headers=H)
    assert r.status_code == 200 and r.json()["result"]["chosen_solver"] == "clarabel_qp"
    w = r.json()["result"]["weights"]
    assert abs(sum(w) - 1) < 1e-6 and max(w) <= 0.2 + 1e-7
    ir = build_instance("P1", 10, synthetic_window(10, 2), 0, load_prereg()["instances"])
    body = {"problem": PortfolioProblem.from_ir(ir).model_dump(mode="json"), "sla": {"mode": "race", "time_budget_ms": 20000}}
    a = client.post("/v2/optimize", json=body, headers={**H, "Idempotency-Key": "abc"})
    b = client.post("/v2/optimize", json=body, headers={**H, "Idempotency-Key": "abc"})
    assert a.status_code == b.status_code == 202 and a.json()["job_id"] == b.json()["job_id"]
    assert b.json()["idempotent_replay"]
    for _ in range(200):
        j = client.get(f"/v2/jobs/{a.json()['job_id']}", headers=H).json()
        if j["status"] in ("done", "failed", "rejected"):
            break
        time.sleep(0.05)
    assert j["status"] == "done" and j["result"]["feasible"] and j["result"]["policy"] == "race"
    fast = {"problem": PortfolioProblem.from_ir(ir).model_dump(mode="json"), "sla": {"mode": "fast"}}
    f = client.post("/v2/optimize", json=fast, headers=H).json()["result"]
    assert f["chosen_solver"] == "safety_net" and not f["fallback_used"]  # asked for: not a fallback
    d = client.get("/v2/router/decisions?limit=5", headers=H).json()["decisions"]
    assert {x["policy"] for x in d} >= {"learned", "race"}
    assert client.get("/v2/jobs/j_nope", headers=H).status_code == 404
    assert client.post("/v2/optimize", json={"problem_ref": "../x"}, headers=H).status_code in (404, 422)


def test_api_pipeline_enqueue_and_registry(client):
    r = client.post("/v2/pipeline/retrain", json={"universes": ["A"]}, headers={**H, "Idempotency-Key": "dag:run1"})
    assert r.status_code == 202
    r2 = client.post("/v2/pipeline/retrain", json={"universes": ["A"]}, headers={**H, "Idempotency-Key": "dag:run1"})
    assert r2.json()["job_id"] == r.json()["job_id"]
    reg = client.get("/v2/registry", headers=H).json()
    assert reg["aliases"]["champion"] == "equal_weight@v1" and reg["audit_chain_valid"]


def test_allocate_needs_curated_data(client):
    r = client.post("/v2/allocate", json={"universe": "C"}, headers=H)
    assert r.status_code in (200, 503)


# ---------------------------------------------------------------------- registry / promotion
def test_registry_audit_chain_detects_tampering(tmp_path):
    reg = Registry(tmp_path / "r")
    m = reg.register("equal_weight", {"strategy": "equal_weight"})
    reg.set_alias("champion", m, reason="init")
    assert reg.verify_audit() and reg.resolve("champion")[0] == m
    lines = reg.audit_path.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["actor"] = "mallory"
    reg.audit_path.write_text("\n".join([json.dumps(rec, sort_keys=True), *lines[1:]]) + "\n")
    assert not reg.verify_audit()
    with pytest.raises(ValueError):
        reg.set_alias("king", m)


def test_statistical_gate_and_paired_test():
    rng = np.random.default_rng(0)
    base = rng.normal(0.0003, 0.01, 2000)
    better = base + rng.normal(0.0012, 0.002, 2000)
    assert sharpe_diff_pvalue(better, base, 500) < 0.05
    assert sharpe_diff_pvalue(base, better, 500) > 0.5
    cfg = OPS["promotion"]["gate"]
    g = statistical_gate(better, base, [0.03, 0.04, 0.09], cfg, 500)
    assert g.passed and g.uplift > 0.05
    g2 = statistical_gate(base * 0.9 + rng.normal(0, 0.001, 2000), base, [0.03, 0.04], cfg, 500)
    assert not g2.passed and g2.reasons


def test_promotion_shadow_canary_promote_and_rollback(tmp_path):
    cfg = OPS["promotion"]
    for alerts_at, expect in ((None, "champion"), (2, "rolled_back")):
        reg = Registry(tmp_path / f"r{expect}")
        champ = reg.register("equal_weight", {"strategy": "equal_weight"})
        reg.set_alias("champion", champ)
        ch = reg.register("hrp", {"strategy": "hrp"})
        p = Promoter(reg, cfg)
        assert p.submit(ch, GateResult(True, 0.99, 0.01, 0.1, 1.1, 1.0)) == "shadow"
        for k in range(6):
            p.on_rebalance(["PerformanceDrift"] if k == alerts_at else [])
        assert reg.models()[ch]["status"] == expect
        assert reg.aliases()["champion"] == (ch if expect == "champion" else champ)
        assert reg.verify_audit()
    reg = Registry(tmp_path / "arch")
    m = reg.register("x", {"strategy": "min_var"})
    assert Promoter(reg, cfg).submit(m, GateResult(False, 0.5, 0.5, -0.1, 0.5, 0.6, ["DSR"])) == "archived"


def test_rollback_list_uses_the_engine_alert_names():
    names = {r.name for r in default_rules(OPS)}
    assert set(OPS["promotion"]["rollback_on"]) <= names and set(OPS["promotion"]["block_promotion_on"]) <= names


def test_round_selects_one_challenger_and_holm_adjusts(tmp_path):
    from pfo.mlops.promotion import gate_family

    rng = np.random.default_rng(1)
    base = rng.normal(0.0003, 0.01, 2000)
    ch = {f"c{i}": base + rng.normal(0.0012 + 0.0002 * i, 0.002, 2000) for i in range(3)}
    ch["weak"] = base * 0.95 + rng.normal(0, 0.002, 2000)
    gates = gate_family(ch, base, [0.03, 0.04, 0.05, 0.06, 0.09], OPS["promotion"]["gate"], 500)
    assert all(g.p_value >= g.p_raw for g in gates.values())
    reg = Registry(tmp_path / "r")
    reg.set_alias("champion", reg.register("equal_weight", {"strategy": "equal_weight"}))
    models = {k: reg.register(k, {"strategy": "hrp"}) for k in ch}
    out = Promoter(reg, OPS["promotion"]).submit_round(models, gates)
    assert list(out.values()).count("shadow") == 1 and out["weak"] == "archived"
    best = max((k for k in gates if gates[k].passed), key=lambda k: gates[k].sharpe_challenger)
    assert out[best] == "shadow" and reg.aliases()["shadow"] == models[best]


def test_canary_is_not_promoted_while_a_blocking_alert_fires(tmp_path):
    cfg = OPS["promotion"]
    reg = Registry(tmp_path / "r")
    reg.set_alias("champion", reg.register("equal_weight", {"strategy": "equal_weight"}))
    ch = reg.register("hrp", {"strategy": "hrp"})
    p = Promoter(reg, cfg)
    p.submit(ch, GateResult(True, 0.99, 0.01, 0.1, 1.1, 1.0))
    for _ in range(cfg["shadow_cycles_min"]):
        p.on_rebalance([])
    p.on_rebalance([])  # canary cycle 1
    p.on_rebalance(["PerformanceDrift"])  # cycle 2 with the alert -> rollback, never promotion
    assert reg.models()[ch]["status"] == "rolled_back" and reg.aliases()["champion"].startswith("equal_weight")


# ---------------------------------------------------------------------- paper trading
@pytest.fixture(scope="module")
def curated_b(tmp_path_factory):
    from pfo.data.curate import curate
    from pfo.data.synthetic import write_synthetic_raw

    raw = tmp_path_factory.mktemp("raw")
    write_synthetic_raw(raw, start="2017-01-02", end="2023-12-29", n_per_region=25, seed=3)
    return curate("B", raw)


def test_paper_trader_matches_backtest_engine_and_logs(curated_b, tmp_path):
    from pfo.paper.trader import PaperTrader
    from pfo.reports.phase6 import backtests, paper_vs_backtest

    d = curated_b
    reg = Registry(tmp_path / "r")
    reg.set_alias("champion", reg.register("equal_weight", {"strategy": "equal_weight"}))
    s, e = len(d.dates) - 200, len(d.dates) - 1
    tr = PaperTrader(d, reg, n_accounts=2, capital=1e6, canary_fraction=0.5)
    led = tr.run(s, e)
    chk = paper_vs_backtest(tr, backtests(d, e, [{"strategy": "equal_weight"}])["equal_weight"])
    assert chk["daily_corr"] > 0.99 and chk["tracking_error_ann"] < 0.02
    nav = pd.DataFrame(led.nav)
    assert set(nav["account"]) == {"acct-0", "acct-1"} and len(led.fills) > 0
    assert all(c >= 0 for c in pd.DataFrame(led.fills)["cost"])
    led.save(tmp_path / "ledger.sqlite")
    assert (tmp_path / "ledger.sqlite").exists()


# ---------------------------------------------------------------------- monitors and alerts
def test_psi_and_drift_monitors():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert D.psi(a, rng.normal(0, 1, 5000)) < 0.05
    assert D.psi(a, rng.normal(1.0, 1, 5000)) > 0.25
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (400, 20)), axis=0)))
    ic = D.forecast_ic(close)
    assert ic.iloc[:272].isna().all() and ic.iloc[300:].notna().all()  # scored only once realised
    r = pd.Series(rng.normal(0.001, 0.01, 300))
    assert np.isfinite(D.rolling_sharpe(r).iloc[-1]) and np.isfinite(D.sharpe_floor(r))


def test_alert_engine_for_duration_and_resolution():
    eng = AlertEngine(default_rules(OPS))
    fired = [eng.evaluate(60.0 * k, {"optimize_p99_ms": 400.0}) for k in range(12)]
    assert "ServiceLatencyHigh" not in fired[9] and "ServiceLatencyHigh" in fired[10]  # for: 10m
    assert "ServiceLatencyHigh" not in eng.evaluate(60.0 * 12, {"optimize_p99_ms": 50.0})
    assert eng.evaluate(0, {"router_requests": 5, "fallback_rate": 0.5}) == []  # too few requests
    assert "SolverFallbackHigh" in eng.evaluate(1, {"router_requests": 50, "fallback_rate": 0.5})


def test_prometheus_rules_match_operations_contract():
    rules = {r["alert"]: r for g in yaml.safe_load((ROOT / "mlops/monitoring/alerts.yml").read_text())["groups"]
             for r in g["rules"]}
    a = OPS["alerts"]
    assert set(rules) == {r.name for r in default_rules(OPS)}
    assert f"> {a['service_latency']['threshold_ms'] / 1000}" in rules["ServiceLatencyHigh"]["expr"]
    assert rules["ServiceLatencyHigh"]["for"] == f"{a['service_latency']['for_minutes']}m"
    assert f"> {a['service_errors']['threshold']}" in rules["ServiceErrorRateHigh"]["expr"]
    assert rules["ServiceErrorRateHigh"]["for"] == f"{a['service_errors']['for_minutes']}m"
    assert f"> {a['solver_fallback']['threshold']}" in rules["SolverFallbackHigh"]["expr"]
    assert f">= {a['solver_fallback']['min_requests']}" in rules["SolverFallbackHigh"]["expr"]
    assert f">= {a['data_drift']['min_features']}" in rules["DataDrift"]["expr"]
    assert f"> {a['budget']['threshold']}" in rules["BudgetHigh"]["expr"]


def test_budget_and_drift_drills(curated_b):
    from pfo.monitoring import drills as DR

    assert DR.budget_drill(OPS).passed
    d = curated_b
    T = len(d.dates)
    r = DR.data_drift_drill(d, slice(T - 4 * 252, T - 252), list(range(T - 150, T, 21)), OPS)
    assert r.passed, r.detail
    assert DR.prediction_drift_drill(d.close, list(range(T - 300, T, 5)), OPS).fired
    r = DR.performance_drift_drill(pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 300)), -1.0, OPS)
    assert r.passed, r.detail


def test_service_drills_short():
    from pfo.monitoring import drills as DR

    res = DR.service_drills(OPS, {"baseline": 3, "fault": 12, "recovery": 5})
    assert [r.alert for r in res] == ["ServiceLatencyHigh", "ServiceErrorRateHigh", "SolverFallbackHigh"]
    assert all(r.passed for r in res), [r.detail for r in res]
    assert os.environ.get("PFO_ENABLE_FAULTS") is None  # restored


def test_airflow_dags_only_enqueue_jobs():
    src = (ROOT / "mlops/airflow/dags/pfo_pipelines.py").read_text()
    compile(src, "pfo_pipelines.py", "exec")
    for dag in ("pfo_daily", "pfo_weekly_retrain", "pfo_nightly_benchmark", "pfo_on_alert_retrain"):
        assert f'_dag("{dag}"' in src
    assert "/v2/pipeline/" in src and "import pfo" not in src  # no ML code in Airflow


def _boot_registry(root: str) -> None:
    r = Registry(root)
    for _ in range(5):
        r.ensure_champion("equal_weight", {"strategy": "equal_weight"})
        r.set_status(r.aliases()["champion"], "registered")


def test_registry_is_safe_across_processes(tmp_path):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")  # what Windows and several uvicorn workers do
    ps = [ctx.Process(target=_boot_registry, args=(str(tmp_path),)) for _ in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    reg = Registry(tmp_path)
    assert all(p.exitcode == 0 for p in ps)
    assert list(reg.models()) == ["equal_weight@v1"] and reg.verify_audit()
    assert len(reg.audit_log()) == 2 + 4 * 5
