"""Hardware adapters: IBM Quantum (gate model) and D-Wave (annealing, hybrid CQM).

Both run **only** when the credentials named in the pre-registration are set
in the environment (``QISKIT_IBM_TOKEN``; ``DWAVE_API_TOKEN``) and stop at the
pre-registered budget. Without credentials ``available()`` is False and the
benchmark records the hardware cells as "not run: no credentials".

Timing is reported end to end (proposal section 9.5): client-side wall clock
including queue, plus the provider's own fields (IBM usage seconds; D-Wave
``qpu_access_time`` / hybrid ``run_time`` and ``charge_time``).
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

from pfo.quantum.heuristics import SampleSet
from pfo.quantum.ir import Compiled


class BudgetExceeded(RuntimeError):
    pass


class _Budget:
    def __init__(self, total_s: float) -> None:
        self.total, self.used = total_s, 0.0

    def check(self, planned: float) -> None:
        if self.used + planned > self.total:
            raise BudgetExceeded(f"QPU budget: {self.used:.0f}s used of {self.total:.0f}s")

    def add(self, s: float) -> None:
        self.used += s


def ibm_available() -> bool:
    return bool(os.environ.get("QISKIT_IBM_TOKEN"))


def dwave_available() -> bool:
    return bool(os.environ.get("DWAVE_API_TOKEN"))


class IBMRunner:
    """Run a transpiled QAOA circuit (angles optimised on the simulator) with SamplerV2."""

    def __init__(self, max_seconds_per_run: float = 60.0, max_seconds_total: float = 300.0) -> None:
        from qiskit_ibm_runtime import QiskitRuntimeService

        self.service = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["QISKIT_IBM_TOKEN"],
                                            instance=os.environ.get("QISKIT_IBM_INSTANCE") or None)
        self.per_run = max_seconds_per_run
        self.budget = _Budget(max_seconds_total)

    def run(self, qc: Any, shots: int = 4000, label: str = "") -> tuple[np.ndarray, dict]:
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_ibm_runtime import SamplerV2

        self.budget.check(self.per_run)
        backend = self.service.least_busy(operational=True, simulator=False, min_num_qubits=qc.num_qubits)
        t0 = time.perf_counter()
        isa = generate_preset_pass_manager(optimization_level=3, backend=backend).run(qc)
        t_compile = time.perf_counter() - t0
        sampler = SamplerV2(mode=backend)
        sampler.options.max_execution_time = int(self.per_run)
        job = sampler.run([isa], shots=shots)
        result = job.result()
        wall = time.perf_counter() - t0
        bitstrings = result[0].data.meas.get_bitstrings()
        n = qc.num_qubits
        x = np.array([[int(b[n - 1 - q]) for q in range(n)] for b in bitstrings], dtype=np.uint8)
        usage = float((job.metrics() or {}).get("usage", {}).get("quantum_seconds", 0.0))
        self.budget.add(max(usage, 1.0))
        return x, {"backend": backend.name, "job_id": job.job_id(), "transpile_s": t_compile, "wall_s": wall,
                   "quantum_seconds": usage, "isa_depth": int(isa.depth()),
                   "isa_two_qubit": int(sum(v for k, v in isa.count_ops().items() if k in ("cz", "ecr", "cx"))),
                   "label": label}


class DWaveRunner:
    """Direct QPU (minor-embedded QUBO) and hybrid CQM runs on D-Wave Leap."""

    def __init__(self, max_runs: int = 20) -> None:
        self.max_runs = max_runs
        self.runs = 0

    def _count(self) -> None:
        if self.runs >= self.max_runs:
            raise BudgetExceeded(f"D-Wave: {self.max_runs} runs used")
        self.runs += 1

    def qpu(self, c: Compiled, reads: int = 1000) -> SampleSet:
        from dwave.system import DWaveSampler, EmbeddingComposite

        from pfo.quantum.heuristics import _qubo_of

        self._count()
        poly, _ = _qubo_of(c)
        bqm = poly.to_bqm()
        t0 = time.perf_counter()
        ss = EmbeddingComposite(DWaveSampler()).sample(bqm, num_reads=reads, return_embedding=True)
        wall = time.perf_counter() - t0
        timing = ss.info.get("timing", {})
        x = ss.record.sample[:, : c.objective.n].astype(np.uint8)
        x = np.repeat(x, ss.record.num_occurrences, axis=0)
        emb = ss.info.get("embedding_context", {}).get("embedding", {})
        return SampleSet("dwave_qpu", x, wall, {"qpu_access_time_us": timing.get("qpu_access_time"),
                                                "physical_qubits": int(sum(len(v) for v in emb.values())),
                                                "chain_strength": ss.info.get("embedding_context", {}).get("chain_strength")})

    def hybrid_cqm(self, c: Compiled, time_limit: float = 5.0) -> SampleSet:
        from dwave.system import LeapHybridCQMSampler

        self._count()
        cqm = c.to_cqm()
        t0 = time.perf_counter()
        ss = LeapHybridCQMSampler().sample_cqm(cqm, time_limit=time_limit)
        wall = time.perf_counter() - t0
        feas = ss.filter(lambda d: d.is_feasible)
        rec = (feas if len(feas) else ss).record
        x = np.array([[row[i] for i in range(c.objective.n)] for row in rec.sample], dtype=np.uint8)
        return SampleSet("dwave_hybrid_cqm", x, wall, {"run_time_us": ss.info.get("run_time"),
                                                       "charge_time_us": ss.info.get("charge_time"),
                                                       "qpu_access_time_us": ss.info.get("qpu_access_time")})
