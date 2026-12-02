"""Phase 4: IR compiler, exact baselines, heuristics, simulators, benchmark plumbing."""

import itertools
import json

import numpy as np
import pytest

pytest.importorskip("dimod")
pytest.importorskip("pyscipopt")

from pfo.quantum import benchmark as B  # noqa: E402
from pfo.quantum import heuristics as H  # noqa: E402
from pfo.quantum import qsim as Q  # noqa: E402
from pfo.quantum.exact import brute_force, scip_exact  # noqa: E402
from pfo.quantum.instances import (  # noqa: E402
    PREREG,
    build_instance,
    instance_library,
    load_prereg,
    prereg_sha256,
    synthetic_window,
)
from pfo.quantum.ir import PortfolioIR, compile_ir  # noqa: E402
from pfo.quantum.poly import BinaryPolynomial, expand_with_ancillas, quadratize  # noqa: E402

PR = load_prereg()


def _inst(problem: str, n: int, seed: int = 3) -> PortfolioIR:
    return build_instance(problem, n, synthetic_window(n, seed), 0, PR["instances"])


def _states(n: int) -> np.ndarray:
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.uint8)


@pytest.mark.parametrize("problem,n", [("P1", 8), ("P2", 5), ("P3", 5), ("P4", 4)])
def test_compiled_energy_equals_true_objective_on_feasible_states(problem, n):
    ir = _inst(problem, n)
    c = compile_ir(ir)
    x = _states(c.objective.n)
    feas = ir.feasible(x)
    assert feas.any()
    np.testing.assert_allclose(c.objective.energy(x[feas]), ir.objective(x[feas]), rtol=1e-9, atol=1e-12)
    cons = c.constraint.energy(x)
    assert np.all(cons[feas] < 1e-12) and np.all(cons[~feas] > 0.5)


def test_higher_order_degree_and_ising_exact():
    ir = _inst("P3", 4)
    c = compile_ir(ir)
    assert c.objective.degree == 4
    terms, off = c.penalised.to_ising()
    x = _states(c.objective.n)
    s = 1 - 2 * x.astype(float)
    e_spin = off + sum(v * np.prod(s[:, list(t)], axis=1) for t, v in terms.items())
    np.testing.assert_allclose(e_spin, c.penalised.energy(x), atol=1e-10)


def test_quadratization_preserves_minimum_and_penalises_wrong_ancillas():
    rng = np.random.default_rng(0)
    p = BinaryPolynomial.from_terms(6, [((i, j, k), rng.normal()) for i, j, k in itertools.combinations(range(6), 3)]
                                    + [((0, 1, 2, 3), 1.5), ((2,), -0.7)])
    q = quadratize(p)
    assert q.poly.degree <= 2
    x = _states(6)
    np.testing.assert_allclose(q.poly.energy(expand_with_ancillas(q, x)), p.energy(x), atol=1e-10)
    assert q.poly.all_energies().min() == pytest.approx(p.all_energies().min(), abs=1e-10)


def test_scip_matches_brute_force():
    for problem, n in [("P1", 10), ("P2", 6), ("P4", 4)]:
        c = compile_ir(_inst(problem, n))
        e, b = scip_exact(c, time_limit=30), brute_force(c)
        assert e.proven
        assert e.value == pytest.approx(b.value, rel=1e-7, abs=1e-10)
        assert c.ir.feasible(e.x[None])[0]


def test_heuristics_return_original_variables_and_postprocessing_repairs():
    c = compile_ir(_inst("P2", 6))
    for ss in (H.simulated_annealing(c, 20, 200, 0), H.tabu(c, 4, 20, 0), H.random_sampling(c, 50, 0)):
        assert ss.x.shape[1] == c.objective.n
    x = H.random_sampling(c, 30, 1).x
    pp, info = H.postprocess(c, x)
    assert c.ir.feasible(pp).all() and info["seconds"] >= 0
    opt = brute_force(c).value
    assert c.ir.objective(pp).min() == pytest.approx(opt, rel=1e-6, abs=1e-10)


def test_native_polynomial_annealing_handles_hubo():
    c = compile_ir(_inst("P4", 4))
    ss = H.polynomial_annealing(c, 16, 100, 0)
    assert ss.solver == "poly_sa_native" and ss.x.shape == (16, c.objective.n)


def test_qaoa_numpy_matches_qiskit_statevector():
    from qiskit.quantum_info import Statevector

    c = compile_ir(_inst("P1", 5))
    angles = [0.4, 0.7, 0.3, 0.2]
    qc = Q.qaoa_circuit(c.penalised, angles, 2).remove_final_measurements(inplace=False)
    probs_qiskit = Statevector(qc).probabilities()  # little-endian: index bit q = qubit q
    cost = c.penalised.all_energies()
    h = (cost - cost.mean()) / np.max(np.abs(cost - cost.mean()))
    psi = np.full(2**5, 2 ** (-5 / 2), dtype=complex)
    for layer in range(2):
        psi = Q._rx_all(psi * np.exp(-1j * angles[layer] * h), 5, angles[2 + layer])
    np.testing.assert_allclose(np.abs(psi) ** 2, probs_qiskit, atol=1e-9)


def test_xy_mixer_preserves_cardinality():
    c = compile_ir(_inst("P1", 8))
    ss = Q.qaoa(c, p=1, mixer="xy", maxiter=20, shots=256, seed=0)
    assert ss.solver == "xy_qaoa"
    assert (ss.x.sum(axis=1) == c.ir.k).all()


def test_bf_dcqo_and_cvar_vqa_run_small():
    c = compile_ir(_inst("P3", 4))
    assert Q.bf_dcqo(c, iterations=2, steps=2, shots=128, seed=0).x.shape == (128, 8)
    assert Q.cvar_vqa(c, reps=1, maxiter=20, shots=64, seed=0).x.shape == (64, 8)


def test_prereg_hash_is_line_ending_independent(tmp_path):
    raw = PREREG.read_bytes()
    crlf = tmp_path / "p.json"
    crlf.write_bytes(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert prereg_sha256(crlf) == prereg_sha256(PREREG)
    assert json.loads(raw)["seeds"]["evaluation"].startswith("0-29")


def test_instance_library_is_deterministic_and_matches_prereg():
    a = instance_library(PR, None, max_size=10)
    b = instance_library(PR, None, max_size=10)
    assert [i.digest() for i in a] == [i.digest() for i in b]
    names = {i.name.split("_r")[0] for i in a}
    assert {"P1_N10", "P2_N6", "P2_N10", "P3_N8", "P4_N5", "P4_N10"} <= names
    assert all(i.meta["source"].startswith("synthetic5f") for i in a)


def test_tts_and_holm():
    assert B.tts99(1.0, 1.0) == 1.0 and B.tts99(1.0, 0.0) == float("inf")
    assert B.tts99(2.0, 0.5) == pytest.approx(2 * np.log(0.01) / np.log(0.5))
    adj = B.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_run_instance_and_statistics_end_to_end():
    ir = _inst("P1", 8)
    r = B.run_instance(ir, PR, [0, 1], 10.0, solvers=["sa", "random", "xy_qaoa", "qaoa"])
    t = B.finalise([r])
    assert set(t["runs"]["solver"]) == {"sa", "random", "xy_qaoa", "qaoa"}
    assert not t["instances"]["solver_beats_proven_optimum"].any()
    assert t["instances"]["brute_matches_scip"].all()
    assert (t["runs"]["pp_gap"] <= 1e-9).all()  # post-processing reaches the optimum at N = 8
    assert len(t["circuits"]) == 2
    s = B.statistics(t, n_boot=50)
    assert {"H1", "H2", "H3", "H4"} <= set(s["hypotheses"])


def test_hardware_not_run_without_credentials(monkeypatch):
    monkeypatch.delenv("QISKIT_IBM_TOKEN", raising=False)
    monkeypatch.delenv("DWAVE_API_TOKEN", raising=False)
    rows = B.hardware_stage([], {"instances": __import__("pandas").DataFrame({"instance": []})}, PR, [])
    assert [r["status"].startswith("not run: no credentials") for r in rows] == [True, True]
