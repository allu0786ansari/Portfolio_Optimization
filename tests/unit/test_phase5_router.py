"""Phase 5: problem IR, certificates, adapters, router policies and guards, selector, evaluation, service."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

pytest.importorskip("dimod")
pytest.importorskip("pyscipopt")

from pfo.quantum.exact import brute_force  # noqa: E402
from pfo.quantum.instances import build_instance, load_prereg, synthetic_window  # noqa: E402
from pfo.quantum.ir import compile_ir  # noqa: E402
from pfo.router import benchmark as RB  # noqa: E402
from pfo.router.adapters import Capabilities, Estimate, RawSolve, default_adapters  # noqa: E402
from pfo.router.certificate import certify_bits, certify_weights  # noqa: E402
from pfo.router.features import FEATURES, instance_features  # noqa: E402
from pfo.router.problem import SLA, PortfolioProblem  # noqa: E402
from pfo.router.router import BudgetGuard, Router  # noqa: E402
from pfo.router.selector import Selector  # noqa: E402

CFG = load_prereg()["instances"]


def _ir(problem="P1", n=8, seed=3):
    return build_instance(problem, n, synthetic_window(n, seed), 0, CFG)


def _light():
    return [a for a in default_adapters(5.0, include_hardware=False) if a.name in ("scip", "sa", "tabu", "cvx_clarabel",
                                                                                    "cvx_osqp")]


class _Bad:
    """Adapter that returns infeasible samples (all ones) or raises."""

    def __init__(self, name="bad", raise_=False, cost=0.0):
        self.name, self.raise_, self.cost = name, raise_, cost

    def capabilities(self):
        return Capabilities("heuristic", ("P1", "P2", "P3", "P4"))

    def estimate(self, ctx):
        return Estimate(0.01, cost_usd=self.cost)

    def solve(self, ctx, seed, time_limit_s):
        if self.raise_:
            raise RuntimeError("provider down")
        return RawSolve(np.ones((5, ctx.compiled.objective.n), np.uint8), 0.0)


def test_problem_roundtrip_and_validation():
    for prob, n in [("P1", 8), ("P2", 5), ("P3", 4), ("P4", 4)]:
        ir = _ir(prob, n)
        p = PortfolioProblem.model_validate_json(PortfolioProblem.from_ir(ir).model_dump_json())
        back = p.to_ir()
        x = np.random.default_rng(0).integers(0, 2, (20, ir.n_vars)).astype(np.uint8)
        np.testing.assert_allclose(back.objective(x), ir.objective(x), rtol=1e-12)
    good = PortfolioProblem.from_ir(_ir("P1", 8)).model_dump()
    with pytest.raises(ValidationError):
        PortfolioProblem(**{**good, "cardinality": None})
    with pytest.raises(ValidationError):
        PortfolioProblem(**{**good, "mu": good["mu"][:-1]})
    p2 = PortfolioProblem.from_ir(_ir("P2", 5)).model_dump()
    with pytest.raises(ValidationError):
        PortfolioProblem(**{**p2, "encoding": {"bits": 1, "lots": 99}})


def test_certificate_rescoring_and_rejections():
    ir = _ir("P2", 5)
    x = np.random.default_rng(1).integers(0, 2, (200, ir.n_vars)).astype(np.uint8)
    certs = certify_bits(ir, x)
    feas = ir.feasible(x)
    assert [c.feasible for c in certs] == list(feas)
    np.testing.assert_allclose([c.objective for c in np.array(certs)[feas]], ir.objective(x[feas]), rtol=1e-12)
    assert not certify_bits(ir, np.full((1, ir.n_vars), 2))[0].feasible  # non-binary
    assert "expected" in certify_bits(ir, np.zeros((1, ir.n_vars + 1)))[0].reason
    mv = _mv(10)
    assert certify_weights(mv, np.full(10, 0.1)).feasible
    assert not certify_weights(mv, np.full(10, 0.11)).feasible  # budget
    w = np.zeros(10)
    w[0] = 1.0
    assert not certify_weights(mv, w).feasible  # upper bound 0.3


def _mv(n=10):
    w = synthetic_window(n, 5)
    return PortfolioProblem(name="mv", problem_class="MV", variables="continuous", universe=w.tickers,
                            mu=(w.x.mean(0) * 21).tolist(), sigma=(np.cov(w.x.T) * 21).tolist(), upper=0.3,
                            sla=SLA(mode="race", time_budget_ms=20_000))


def test_race_returns_certified_optimum_with_provenance():
    ir = _ir("P1", 10)
    r = Router(_light(), max_workers=2)
    res = r.solve(PortfolioProblem.from_ir(ir, SLA(mode="race", time_budget_ms=30_000)))
    assert res.feasible and not np.isinf(res.objective)
    assert res.objective == pytest.approx(brute_force(compile_ir(ir)).value, rel=1e-9, abs=1e-12)
    names = {c.solver for c in res.candidates}
    assert {"scip", "sa", "tabu", "safety_net"} <= names
    assert res.gap_to_bound is not None and res.gap_to_bound < 1e-6
    assert abs(sum(res.weights) - 1) < 1e-9 and res.provenance["seed"] == res.candidates[0].seed


def test_safety_net_used_when_candidates_are_infeasible():
    r = Router([_Bad()], max_workers=1)
    res = r.solve(PortfolioProblem.from_ir(_ir("P1", 8), SLA(mode="race", polish=False)))
    bad = [c for c in res.candidates if c.solver == "bad"][0]
    assert bad.status == "infeasible" and bad.feasible_rate == 0.0
    assert res.feasible and res.fallback_used and res.chosen_solver == "safety_net"


def test_circuit_breaker_and_budget_guard():
    r = Router([_Bad("flaky", raise_=True), _Bad("paid", cost=5.0)], max_workers=1,
               budget=BudgetGuard({"paid": 4.0}))
    p = PortfolioProblem.from_ir(_ir("P1", 8), SLA(mode="race", polish=False))
    for _ in range(3):
        res = r.solve(p)
        assert res.feasible  # the safety net answers even when every adapter fails
        assert [c.status for c in res.candidates if c.solver == "flaky"] == ["failed"]
        assert "paid" not in {c.solver for c in res.candidates}  # over the monthly allowance
    assert "flaky" not in r.capable(r_ctx(p))
    with pytest.raises(ValueError):
        r.solve(p, solver="nonexistent")


def r_ctx(p):
    from pfo.router.adapters import Context

    return Context.build(p)


def test_continuous_mv_race():
    import cvxpy as cp

    mv = _mv(10)
    res = Router(_light(), max_workers=2).solve(mv)
    assert res.feasible and res.chosen_solver.startswith("cvx_")
    a = mv.arrays()
    w = cp.Variable(10)
    prob = cp.Problem(cp.Minimize(-a["mu"] @ w + 2.5 * cp.quad_form(w, a["sigma"])), [cp.sum(w) == 1, w >= 0, w <= 0.3])
    prob.solve(solver="CLARABEL")
    assert res.objective == pytest.approx(prob.value, abs=1e-7)


def _table():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        f = {k: float(rng.normal()) for k in FEATURES}
        for s, base in (("fast", 0.1), ("exact", 2.0)):
            gap = abs(rng.normal(0.05 if s == "fast" else 0.0, 0.01)) * (1 + f["n_assets"] ** 2)
            rows.append({**f, "instance": f"i{i}", "solver": s, "gap": gap, "seconds": base * (1 + abs(f["log_n_vars"]))})
    return pd.DataFrame(rows)


def test_selector_fit_rank_thompson_and_persistence(tmp_path):
    t = _table()
    sel = Selector.fit(t, alpha=0.001, beta=0.01, n_boot=3)
    f = {k: 0.0 for k in FEATURES}
    ranked = sel.rank(f, ["fast", "exact"], time_budget_s=30)
    assert {"solver", "gap_q50", "time_q50", "utility"} <= set(ranked.columns)
    assert ranked.iloc[0]["solver"] == "exact"  # 5 % gap costs more than 2 s at alpha = 0.001
    assert sel.rank(f, ["fast", "exact"], time_budget_s=0.5).iloc[0]["solver"] == "fast"  # SLA
    assert sel.thompson(f, ["fast", "exact"], np.random.default_rng(0)) in ("fast", "exact")
    sel.save(tmp_path / "s.joblib")
    assert Selector.load(tmp_path / "s.joblib").rank(f, ["fast", "exact"], 30).iloc[0]["solver"] == "exact"


def test_matrix_and_offline_policies_end_to_end():
    pr = RB.load_prereg()
    irs = RB.sample_instances(pr, "train", None, per_class=2, classes=("P1", "P4"))
    assert all(i.meta["split"] == "train" and i.meta["source"].startswith("synthetic") for i in irs)
    res = [RB.run_matrix_instance(i, 5.0, ["scip", "sa", "tabu"]) for i in irs]
    m = RB.matrix_frame(res)
    assert (m.groupby("instance")["gap"].min() == 0).all()
    sel = Selector.fit(m[m["solver"] != "safety_net"], 0.001, 0.01, n_boot=2)
    ev, shadow = RB.evaluate_policies(m, sel, "sa", 0.001, 30.0, "deployed", shadow_rate=1.0)
    assert set(ev["policy"]) == set(RB.POLICIES)
    assert (ev.loc[ev["policy"] == "oracle", "regret"] == 0).all()
    assert ev["feasible"].all() and shadow["logged"] == len(irs)
    s = RB.summarise(ev, 50)
    race = s.set_index("policy").loc["race_all"]
    assert race["mean_cpu_s"] >= s.set_index("policy").loc["learned", "mean_cpu_s"]


def test_instance_features_are_finite():
    for prob, n in [("P1", 12), ("P3", 4)]:
        f = instance_features(compile_ir(_ir(prob, n)))
        assert set(FEATURES) <= set(f) and np.isfinite(list(f.values())).all()


def test_service_auth_sync_async_and_refs(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from pfo.router.service import create_app

    ir = _ir("P1", 8)
    ir.save(tmp_path / f"{ir.name}.npz")
    app = create_app(Router(_light(), max_workers=2), instance_dir=tmp_path)
    c = TestClient(app)
    monkeypatch.delenv("API_KEY", raising=False)
    assert c.get("/v2/solvers").status_code == 503
    monkeypatch.setenv("API_KEY", "k")
    assert c.get("/v2/solvers", headers={"X-API-Key": "nope"}).status_code == 401
    h = {"X-API-Key": "k"}
    assert c.get("/health").json() == {"status": "ok"}
    names = {s["name"] for s in c.get("/v2/solvers", headers=h).json()["solvers"]}
    assert {"scip", "sa", "tabu"} <= names
    body = {"problem": PortfolioProblem.from_ir(ir).model_dump(mode="json"), "sla": {"mode": "race", "time_budget_ms": 8000}}
    r = c.post("/v2/optimize", json=body, headers=h)
    assert r.status_code == 200 and r.json()["result"]["feasible"]
    r = c.post("/v2/optimize", json={"problem_ref": ir.name, "solver": "sa", "wait": False}, headers=h)
    assert r.status_code == 202
    jid = r.json()["job_id"]
    import time

    for _ in range(100):
        j = c.get(f"/v2/jobs/{jid}", headers=h).json()
        if j["status"] in ("done", "failed", "rejected"):
            break
        time.sleep(0.1)
    assert j["status"] == "done" and j["result"]["policy"] == "pinned"
    assert c.post("/v2/optimize", json={"problem_ref": "../secret"}, headers=h).status_code == 404
    assert c.post("/v2/optimize", json={"problem_ref": ir.name, "solver": "warp"}, headers=h).status_code == 422
    assert c.get("/v2/jobs/j_missing", headers=h).status_code == 404


def test_selector_handles_solvers_with_few_training_rows():
    # regression: a solver with 1-2 rows (gate-model simulators on quick runs) crashed GBM subsampling
    t = _table()
    rare = t[t["solver"] == "fast"].head(1).assign(solver="rare")
    few = t[t["solver"] == "fast"].head(12).assign(solver="few")
    sel = Selector.fit(pd.concat([t, rare, few]), 0.001, 0.01, n_boot=3)
    f = {k: 0.0 for k in FEATURES}
    r = sel.rank(f, ["fast", "exact", "rare", "few"], 30)
    assert set(r["solver"]) == {"fast", "exact", "rare", "few"} and np.isfinite(r["utility"]).all()
    assert sel.thompson(f, ["rare"], np.random.default_rng(0)) == "rare"
