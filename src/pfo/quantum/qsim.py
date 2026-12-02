"""Gate-model algorithms simulated exactly (statevector, numpy) - and their Qiskit circuits.

Simulation uses the diagonal of the cost Hamiltonian (the polynomial's energy
of every basis state), so k-local terms cost nothing extra: this is how the
*native* HUBO is simulated without quadratization. ``qaoa_circuit`` builds the
equivalent Qiskit circuit (``PauliEvolutionGate`` of the Ising
``SparsePauliOp``) for transpilation statistics and hardware runs; a test
checks that both give the same state.

* ``qaoa``      - standard QAOA (X mixer, |+>^n start) on the penalised HUBO/QUBO,
                  or **XY-QAOA** (ring XY mixer, Dicke-state start) for P1, which keeps
                  the cardinality exactly - no penalty needed. Angles optimised with
                  COBYLA on the **CVaR** of the energy distribution (Barkoutsos et al. 2020).
* ``cvar_vqa``  - hardware-efficient ansatz (RY layers, CZ ring) trained on CVaR of sampled
                  energies - the IBM-Vanguard recipe; local search is applied later, separately.
* ``bf_dcqo``   - an **open approximation** of bias-field digitized counterdiabatic optimisation
                  (Cadavid et al. 2024): product start state tilted by a bias field, first-order
                  counterdiabatic rotations (one Y, other Zs, for every Ising term) in the impulse
                  regime, sampling, bias update from the best samples; repeated. Not Kipu Quantum's
                  implementation (that is a managed IBM function this project cannot access).

All return a ``SampleSet`` of ``shots`` measured bitstrings plus timing.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import minimize

from pfo.quantum.heuristics import SampleSet
from pfo.quantum.ir import Compiled
from pfo.quantum.poly import BinaryPolynomial

MAX_QUBITS = 20


def _bits(n: int) -> np.ndarray:
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)


def _apply_1q(psi: np.ndarray, n: int, q: int, u: np.ndarray) -> np.ndarray:
    t = psi.reshape([2] * n)  # axis k <-> qubit n-1-k (C order, little endian index)
    ax = n - 1 - q
    t = np.moveaxis(np.tensordot(u, t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def _rx_all(psi: np.ndarray, n: int, beta: float) -> np.ndarray:
    c, s = np.cos(beta), -1j * np.sin(beta)
    u = np.array([[c, s], [s, c]])
    for q in range(n):
        psi = _apply_1q(psi, n, q, u)
    return psi


def _xy_ring(psi: np.ndarray, n: int, beta: float) -> np.ndarray:
    """exp(-i beta (XX + YY)/2) on (q, q+1 mod n): rotates |..01..> <-> |..10..> amplitudes."""
    idx = np.arange(2**n)
    c, s = np.cos(beta), -1j * np.sin(beta)
    pairs = [(q, (q + 1) % n) for q in range(n)] if n > 2 else [(0, 1)]
    for a, b in pairs:
        ba = (idx >> a) & 1
        bb = (idx >> b) & 1
        sel = np.flatnonzero((ba == 1) & (bb == 0))
        partner = sel ^ ((1 << a) | (1 << b))
        x, y = psi[sel].copy(), psi[partner].copy()
        psi[sel] = c * x + s * y
        psi[partner] = s * x + c * y
    return psi


def dicke_state(n: int, k: int) -> np.ndarray:
    hw = _bits(n).sum(axis=1)
    psi = (hw == k).astype(complex)
    return psi / np.linalg.norm(psi)


def cvar(energies: np.ndarray, probs: np.ndarray, alpha: float) -> float:
    order = np.argsort(energies)
    e, p = energies[order], probs[order]
    cum = np.cumsum(p)
    k = int(np.searchsorted(cum, alpha))
    take = p[: k + 1].copy()
    take[-1] -= cum[k] - alpha if cum[k] > alpha else 0.0
    return float((e[: k + 1] * take).sum() / max(take.sum(), 1e-15))


def _sample(probs: np.ndarray, n: int, shots: int, rng: np.random.Generator) -> np.ndarray:
    probs = np.clip(probs.real, 0, None)
    idx = rng.choice(len(probs), size=shots, p=probs / probs.sum())
    return ((idx[:, None] >> np.arange(n)) & 1).astype(np.uint8)


def _check(n: int) -> None:
    if n > MAX_QUBITS:
        raise ValueError(f"{n} qubits exceed the statevector limit ({MAX_QUBITS})")


def qaoa(c: Compiled, p: int = 2, mixer: str = "x", alpha: float = 0.2, maxiter: int = 150, shots: int = 1024,
         seed: int = 0) -> SampleSet:
    n = c.objective.n
    _check(n)
    rng = np.random.default_rng(seed)
    if mixer == "xy":
        if c.ir.problem != "P1":
            raise ValueError("XY mixer preserves Hamming weight: only for P1 (1 bit per asset)")
        cost = c.objective.all_energies()  # constraint kept by the mixer: no penalty
        psi0 = dicke_state(n, c.ir.k)
    else:
        cost = c.penalised.all_energies()
        psi0 = np.full(2**n, 2 ** (-n / 2), dtype=complex)
    scale = np.max(np.abs(cost - cost.mean())) or 1.0
    h = (cost - cost.mean()) / scale  # normalised phases; ordering of states unchanged

    def state(theta: np.ndarray) -> np.ndarray:
        psi = psi0.copy()
        for layer in range(p):
            psi = psi * np.exp(-1j * theta[layer] * h)
            psi = _xy_ring(psi, n, theta[p + layer]) if mixer == "xy" else _rx_all(psi, n, theta[p + layer])
        return psi

    def f(theta: np.ndarray) -> float:
        return cvar(cost, np.abs(state(theta)) ** 2, alpha)

    t0 = time.perf_counter()
    x0 = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)])
    res = minimize(f, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.5})
    probs = np.abs(state(res.x)) ** 2
    samples = _sample(probs, n, shots, rng)
    sec = time.perf_counter() - t0
    name = "xy_qaoa" if mixer == "xy" else ("qaoa_native" if c.objective.degree > 2 else "qaoa")
    return SampleSet(name, samples, sec, {"p": p, "evals": int(res.nfev), "cvar": float(res.fun),
                                          "angles": res.x.tolist(), "qubits": n})


def cvar_vqa(c: Compiled, reps: int = 2, alpha: float = 0.1, maxiter: int = 200, shots: int = 1024,
             seed: int = 0) -> SampleSet:
    n = c.objective.n
    _check(n)
    rng = np.random.default_rng(seed)
    cost = c.penalised.all_energies()
    bits = _bits(n)
    cz_phase = np.ones(2**n)
    for q in range(n if n > 2 else 1):
        a, b = q, (q + 1) % n
        cz_phase *= np.where((bits[:, a] == 1) & (bits[:, b] == 1), -1.0, 1.0)

    def state(theta: np.ndarray) -> np.ndarray:
        psi = np.zeros(2**n, dtype=complex)
        psi[0] = 1.0
        k = 0
        for layer in range(reps + 1):
            for q in range(n):
                cth, sth = np.cos(theta[k] / 2), np.sin(theta[k] / 2)
                psi = _apply_1q(psi, n, q, np.array([[cth, -sth], [sth, cth]]))
                k += 1
            if layer < reps:
                psi = psi * cz_phase
        return psi

    t0 = time.perf_counter()
    x0 = rng.uniform(0, np.pi, n * (reps + 1))
    res = minimize(lambda th: cvar(cost, np.abs(state(th)) ** 2, alpha), x0, method="COBYLA",
                   options={"maxiter": maxiter, "rhobeg": 0.5})
    samples = _sample(np.abs(state(res.x)) ** 2, n, shots, rng)
    return SampleSet("cvar_vqa", samples, time.perf_counter() - t0,
                     {"reps": reps, "evals": int(res.nfev), "cvar": float(res.fun), "qubits": n})


def bf_dcqo(c: Compiled, iterations: int = 5, steps: int = 3, alpha_cvar: float = 0.1, shots: int = 1024,
            seed: int = 0, h_x: float = 1.0) -> SampleSet:
    n = c.objective.n
    _check(n)
    rng = np.random.default_rng(seed)
    pen = c.penalised
    cost = pen.all_energies()
    ising, _ = pen.to_ising()
    jmax = max((abs(v) for v in ising.values()), default=1.0)
    idx = np.arange(2**n)
    bits = _bits(n)
    # For target qubit a, all CD terms J_T Y_a Z_{T\a} commute; their sum is Y_a (x) D_a with the diagonal
    # D_a(x) = dE/ds_a = (E(x_a = 0) - E(x_a = 1)) / 2 (exact for multilinear Ising energies).
    grads = []
    for a in range(n):
        e0 = cost[idx & ~(1 << a)]
        e1 = cost[idx | (1 << a)]
        grads.append((e0 - e1) / 2.0 / jmax)
    ysign = 1j * (1.0 - 2.0 * bits)  # Y|x> = i (-1)^{x_a} |x xor e_a>
    hb = np.zeros(n)
    best_samples = []
    t0 = time.perf_counter()
    for _ in range(iterations):
        # ground state of -(h_x X + h_b Z) on each qubit: RY(theta) |0>, theta = atan2(h_x, h_b)
        psi = np.zeros(2**n, dtype=complex)
        psi[0] = 1.0
        for q in range(n):
            th = np.arctan2(h_x, hb[q])
            psi = _apply_1q(psi, n, q, np.array([[np.cos(th / 2), -np.sin(th / 2)], [np.sin(th / 2), np.cos(th / 2)]]))
        # first-order counterdiabatic rotations in the impulse regime, Trotterised per target qubit
        for k in range(steps):
            lam = np.sin(np.pi * (k + 0.5) / (2 * steps)) ** 2
            angle = (np.pi / (2 * steps)) * lam
            for a in range(n):
                theta = angle * grads[a]  # diagonal in the other qubits: same before and after the flip of a
                flip = idx ^ (1 << a)
                ppsi = np.empty_like(psi)
                ppsi[flip] = ysign[:, a] * psi
                psi = np.cos(theta) * psi - 1j * np.sin(theta) * ppsi
        probs = np.abs(psi) ** 2
        s = _sample(probs, n, shots, rng)
        e = pen.energy(s)
        keep = s[np.argsort(e)[: max(1, int(alpha_cvar * shots))]]
        best_samples.append(s)
        hb = (1.0 - 2.0 * keep.mean(axis=0)) * 2.0  # bias toward the best samples' magnetisation
    samples = best_samples[-1]
    return SampleSet("bf_dcqo_open", samples, time.perf_counter() - t0,
                     {"iterations": iterations, "steps": steps, "ising_terms": len(ising), "qubits": n})


# ---------------------------------------------------------------------- Qiskit circuits (hardware path)
def qaoa_circuit(poly: BinaryPolynomial, angles: list[float], p: int, mixer: str = "x",
                 k: int | None = None) -> Any:
    """QAOA circuit for given angles: PauliEvolutionGate of the (normalised) Ising cost, RX or XY mixer."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp, Statevector

    n = poly.n
    energies = poly.all_energies() if n <= MAX_QUBITS else None
    scale = 1.0
    shift = 0.0
    if energies is not None:
        shift = energies.mean()
        scale = np.max(np.abs(energies - shift)) or 1.0
    op = poly.to_sparse_pauli()
    op = SparsePauliOp.from_list([(lab, c) for lab, c in op.to_list() if set(lab) != {"I"}]).simplify()
    qc = QuantumCircuit(n)
    if mixer == "xy":
        qc.initialize(Statevector(dicke_state(n, int(k or 1))), range(n))
    else:
        qc.h(range(n))
    for layer in range(p):
        qc.append(PauliEvolutionGate(op, time=angles[layer] / scale), range(n))
        if mixer == "xy":
            for q in range(n if n > 2 else 1):
                a, b = q, (q + 1) % n
                qc.rxx(angles[p + layer], a, b)
                qc.ryy(angles[p + layer], a, b)
        else:
            qc.rx(2 * angles[p + layer], range(n))
    qc.measure_all()
    return qc


def transpile_stats(qc: Any, basis: tuple[str, ...] = ("rz", "sx", "x", "cz")) -> dict:
    from qiskit import transpile

    t = transpile(qc.remove_final_measurements(inplace=False), basis_gates=list(basis), optimization_level=1,
                  seed_transpiler=0)
    ops = t.count_ops()
    return {"depth": int(t.depth()), "two_qubit_gates": int(ops.get("cz", 0)), "ops": {k: int(v) for k, v in ops.items()}}
