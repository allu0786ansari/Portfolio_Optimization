"""Classical and quantum-inspired heuristics on the compiled (penalised) QUBO/HUBO.

All return a ``SampleSet``: bitstrings over the *original* encoding variables
(ancillas removed), the wall-clock time of the solver call, and solver info.
Feasibility repair and local search are separate (``postprocess``) so that
their contribution is measured on its own (proposal section 9.5, attribution).

* ``simulated_annealing``  dwave-samplers SA on the QUBO (quadratized if needed)
* ``tabu``                 dwave-samplers Tabu search on the QUBO
* ``simulated_bifurcation`` ballistic SB (Goto et al.) via the simulated-bifurcation package
* ``polynomial_annealing`` native HUBO simulated annealing (no ancillas), numpy, replica-parallel
* ``random_sampling``      control with the same number of samples
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pfo.quantum.ir import Compiled
from pfo.quantum.poly import BinaryPolynomial, Quadratized, quadratize


@dataclass
class SampleSet:
    solver: str
    x: np.ndarray  # (S, n) uint8 over the original variables
    seconds: float
    info: dict = field(default_factory=dict)


def _qubo_of(c: Compiled) -> tuple[BinaryPolynomial, Quadratized | None]:
    p = c.penalised
    if p.degree <= 2:
        return p, None
    q = quadratize(p)
    return q.poly, q


def simulated_annealing(c: Compiled, reads: int = 100, sweeps: int = 1000, seed: int = 0) -> SampleSet:
    from dwave.samplers import SimulatedAnnealingSampler

    poly, q = _qubo_of(c)
    bqm = poly.to_bqm()
    t0 = time.perf_counter()
    ss = SimulatedAnnealingSampler().sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    sec = time.perf_counter() - t0
    x = ss.record.sample[:, : c.objective.n].astype(np.uint8)
    return SampleSet("sa" + ("_quadratized" if q else ""), x, sec, {"n_qubo_vars": poly.n})


def tabu(c: Compiled, reads: int = 20, timeout_ms: int = 100, seed: int = 0) -> SampleSet:
    from dwave.samplers import TabuSampler

    poly, q = _qubo_of(c)
    bqm = poly.to_bqm()
    t0 = time.perf_counter()
    ss = TabuSampler().sample(bqm, num_reads=reads, timeout=timeout_ms, seed=seed)
    sec = time.perf_counter() - t0
    x = ss.record.sample[:, : c.objective.n].astype(np.uint8)
    return SampleSet("tabu" + ("_quadratized" if q else ""), x, sec, {"n_qubo_vars": poly.n})


def simulated_bifurcation(c: Compiled, agents: int = 128, max_steps: int = 5000, seed: int = 0) -> SampleSet:
    import simulated_bifurcation as sb
    import torch

    poly, q = _qubo_of(c)
    quad, lin, off = poly.to_qubo_arrays()
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    vec, _ = sb.minimize(torch.tensor(quad, dtype=torch.float32), torch.tensor(lin, dtype=torch.float32),
                         float(off), domain="binary", agents=agents, max_steps=max_steps, best_only=False,
                         verbose=False)
    sec = time.perf_counter() - t0
    x = vec.cpu().numpy().reshape(-1, poly.n)[:, : c.objective.n].round().astype(np.uint8)
    return SampleSet("sb" + ("_quadratized" if q else ""), x, sec, {"n_qubo_vars": poly.n})


def polynomial_annealing(c: Compiled, reads: int = 64, sweeps: int = 500, seed: int = 0,
                         beta_range: tuple[float, float] | None = None) -> SampleSet:
    """Metropolis single-flip annealing directly on the HUBO (all replicas updated together)."""
    p = c.penalised
    rng = np.random.default_rng(seed)
    n = p.n
    x = rng.integers(0, 2, (reads, n)).astype(np.uint8)
    p.neighbours()  # build adjacency once (excluded from timing like dimod's BQM construction)
    if beta_range is None:
        # hot: accept typical single-flip changes with p ~ 0.5; cold: reject the smallest change with p ~ 0.01
        d = np.abs(np.concatenate([p.flip_delta(x, i) for i in range(n)]))
        d = d[d > 0]
        lo = np.log(2) / np.percentile(d, 50) if len(d) else 0.1
        hi = np.log(100) / max(np.percentile(d, 1), 1e-12) if len(d) else 10.0
        beta_range = (lo, hi)
    betas = np.geomspace(beta_range[0], beta_range[1], sweeps)
    t0 = time.perf_counter()
    for beta in betas:
        for i in rng.permutation(n):
            dlt = p.flip_delta(x, i)
            accept = (dlt <= 0) | (rng.random(reads) < np.exp(-beta * np.clip(dlt, 0, None)))
            x[accept, i] ^= 1
    sec = time.perf_counter() - t0
    return SampleSet("poly_sa_native", x, sec, {"beta_range": list(beta_range)})


def random_sampling(c: Compiled, reads: int = 100, seed: int = 0) -> SampleSet:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    x = rng.integers(0, 2, (reads, c.objective.n)).astype(np.uint8)
    return SampleSet("random", x, time.perf_counter() - t0)


# ---------------------------------------------------------------------- post-processing
def _local_search_quadratic(c: Compiled, cur: np.ndarray, cap: int, scale: float, max_rounds: int) -> np.ndarray:
    """O(N^2) per round: exact objective change of every move i -> j for quadratic objectives (P1, P2)."""
    ir = c.ir
    if ir.problem == "P1":
        rw, mw = ir.theta
        kap = 0.0
    else:
        rw, mw, kap = ir.gamma, 1.0, (ir.kappa if ir.w0 is not None else 0.0)
    sig = ir.sigma
    dsig = np.diag(sig)
    w0 = ir.w0 if ir.w0 is not None else np.zeros(ir.n_assets)
    cur = cur.copy()
    d = scale
    for _ in range(max_rounds):
        w = cur * d
        grad = 2 * rw * (sig @ w) - mw * ir.mu + 2 * kap * (w - w0)
        curv = rw * (dsig[:, None] + dsig[None, :] - 2 * sig) + 2 * kap  # (i, j)
        delta = d * (grad[None, :] - grad[:, None]) + d * d * curv  # move one lot from i to j
        ok = (cur[:, None] > 0) & (cur[None, :] < cap)
        np.fill_diagonal(ok, False)
        delta = np.where(ok, delta, np.inf)
        k = int(np.argmin(delta))
        i, j = divmod(k, ir.n_assets)
        if not np.isfinite(delta[i, j]) or delta[i, j] >= -1e-15:
            break
        cur[i] -= 1
        cur[j] += 1
    return cur


def _encode_lots(c: Compiled, lots: np.ndarray) -> np.ndarray:
    ir = c.ir
    if ir.problem == "P1":
        return lots.astype(np.uint8)
    return ((lots.astype(int)[:, :, None] >> np.arange(ir.bits)) & 1).reshape(lots.shape[0], -1).astype(np.uint8)


def postprocess(c: Compiled, x: np.ndarray, max_rounds: int = 200) -> tuple[np.ndarray, dict[str, Any]]:
    """Repair to the budget (greedy single-lot moves) and improve with lot-preserving 1-moves (i -> j).

    Works in lot space, so it is the same for every encoding; returns new bitstrings and timing.
    """
    ir = c.ir
    t0 = time.perf_counter()
    lots = ir.lots_of(x).astype(int)
    target = ir.k if ir.problem == "P1" else ir.lots
    cap = 1 if ir.problem == "P1" else 2**ir.bits - 1
    scale = 1.0 / target

    def obj(nn: np.ndarray) -> np.ndarray:
        return ir.objective_w(nn * scale)

    out = np.empty_like(lots)
    for s in range(lots.shape[0]):
        cur = lots[s].copy()
        while cur.sum() != target:  # repair: add or remove the single lot that hurts least
            step = 1 if cur.sum() < target else -1
            cand = np.flatnonzero(cur < cap) if step == 1 else np.flatnonzero(cur > 0)
            trial = np.repeat(cur[None], len(cand), axis=0)
            trial[np.arange(len(cand)), cand] += step
            cur = trial[int(np.argmin(obj(trial)))]
        if ir.problem in ("P1", "P2"):
            cur = _local_search_quadratic(c, cur, cap, scale, max_rounds)
        else:
            best = float(obj(cur[None])[0])
            for _ in range(max_rounds):  # best-improvement lot moves i -> j
                src = np.flatnonzero(cur > 0)
                dst = np.flatnonzero(cur < cap)
                ii, jj = np.meshgrid(src, dst, indexing="ij")
                mask = ii != jj
                ii, jj = ii[mask], jj[mask]
                if len(ii) == 0:
                    break
                trial = np.repeat(cur[None], len(ii), axis=0)
                trial[np.arange(len(ii)), ii] -= 1
                trial[np.arange(len(ii)), jj] += 1
                vals = obj(trial)
                k = int(np.argmin(vals))
                if vals[k] >= best - 1e-15:
                    break
                cur, best = trial[k], float(vals[k])
        out[s] = cur
    return _encode_lots(c, out), {"seconds": time.perf_counter() - t0}
