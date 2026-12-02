# Phase 4 runlog — Quantum track (proposal Weeks 11–14)

| | |
|---|---|
| Branch | `phase4` (from `main` @ `fecec2d`, after the Phase 3 merge) |
| Dates | 2026-12-02 |
| Exit gate (proposal §12) | *Pre-registered benchmark executed; results stored* |
| Result | **PASS on real instances**: 36 pre-registered instances, 30 seeds, every applicable solver; 184 solver × instance cells run, 0 missing, exact baseline consistent, holdout untouched. Hardware cells: *not run, no credentials*. Workflow runs [46806168322](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46806168322) (compute) and [46841127702](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46841127702) (aggregate); [report](artifacts/real/report.md) |
| How to run | [`PHASE4_HOW_TO_RUN.md`](PHASE4_HOW_TO_RUN.md) |
| Merged | 2026-12-02, after the user's local Windows run (`phase4-smoke` and `phase4-report --quick` on real data: 14 instances, 3 seeds, 8 workers, 3.9 min, exit gate PASS) |

## 0. Pre-registration

`config/quantum_prereg.json` was written and committed (commit `45c7da7`, SHA-256
`24e3e187d56cb929c6db6ebc15d1f2abf66fe612058510890b5f27e399168899`) **before** the benchmark was run on
real instances. It fixes:

* **RQ3** and four hypotheses:
  * H1 — on the QUBO classes P1/P2 no quantum or quantum-inspired solver has a lower median raw gap than
    simulated annealing (paired Wilcoxon, Holm, α = 0.05);
  * H2 — on the HUBO classes P3/P4 the native higher-order solver is no worse than the same family on the
    quadratized QUBO, with fewer variables;
  * H3 — classical post-processing closes most of every solver's gap, even random sampling's, so the quantum
    contribution must be judged on raw samples against a random-sampling control;
  * H4 — XY-mixer QAOA (Dicke start) has a higher feasible-sample rate than penalty QAOA on P1.
* **Instances** — P1 cardinality (N = 10…250, K = 20 % N), P2 discretised MV with turnover (N = 6…100, 2 bits),
  P3 higher moments, CRRA Taylor expansion to the 4th order (N = 8…20, 2 bits), P4 non-linear impact
  |d|^1.5 fitted by a d² + b d⁴ (N = 5…50, 3 bits); two instances per size from the global universe on
  2019-06-28 and 2023-06-30 (before the holdout), 5-factor synthetic when the universe has too few names
  (only P1 N = 250).
* **Baseline** — SCIP, integer lot formulation of the same encoding, 120 s; brute force cross-check ≤ 20 variables.
* **Solvers and budgets**, 30 evaluation seeds, penalty-tuning rule and seeds, post-processing rule,
  metrics (raw / post-processed gap, feasibility, hit at 0.1 %, TTS99, depth and two-qubit gates), statistics,
  hardware gates and budgets, and the deferral of P5 (QOBLIB).

The one deviation from the proposal text is recorded in the file itself: P5 (QOBLIB class 06) is deferred,
because the instances are hosted outside GitHub and need a format adapter.

## 1. Environment

Development in the cloud sandbox (Python 3.12, uv 0.11.32); the full benchmark on GitHub Actions
(`phase4-real-data.yml`: download → curate C → leakage + Phase 4 tests → instance library → one job per class
in parallel → aggregate → commit → gate). New extra `quantum`: dimod 0.12.23, dwave-samplers 1.9.0,
dwave-system 1.37.0, qiskit 2.6.2, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1, simulated-bifurcation 2.0.0
(torch CPU). All have Windows wheels.

## 2. What was built

| Module | What it does |
|---|---|
| `quantum/poly.py` | `BinaryPolynomial` (any degree): energies (batched, memory-bounded), single-flip deltas, Ising and `SparsePauliOp` forms, QUBO arrays, `dimod` BQM; Rosenberg quadratization (most frequent pair, sufficient penalty) |
| `quantum/ir.py` | `PortfolioIR` for P1–P4 (binary-expanded lots), true objective in weight space, compiler to the polynomial, budget constraint (Σ − L)², automatic penalty (2 × the largest single-variable coefficient mass), `Compiled.to_cqm()` for D-Wave hybrid; content hash per instance |
| `quantum/exact.py` | SCIP in integer lot space (far fewer variables than the binary form; flower separator off for dense quartics), brute force |
| `quantum/heuristics.py` | SA and Tabu (dwave-samplers), simulated bifurcation, native polynomial SA (Metropolis on the HUBO), random sampling; post-processing = repair to the budget + best-improvement lot moves |
| `quantum/qsim.py` | exact statevector QAOA (X mixer; XY ring mixer with Dicke start), CVaR-VQA (RY + CZ ring), open BF-DCQO approximation (bias field + first-order counterdiabatic terms); Qiskit circuit builder with `PauliEvolutionGate`, verified equal to the numpy simulator; transpile statistics |
| `quantum/hardware.py` | IBM Runtime `SamplerV2` on the least busy device, D-Wave QPU (minor embedding) and hybrid CQM, with budget guards and provider timing; only with `QISKIT_IBM_TOKEN` / `DWAVE_API_TOKEN` |
| `quantum/instances.py` | the pre-registered instance library, built deterministically; refuses dates in the holdout |
| `quantum/benchmark.py` | per instance: SCIP baseline, penalty tuning, every applicable solver × seeds with timed post-processing, circuit statistics; aggregation against the best known value; bootstrap CIs, Wilcoxon vs SA with Holm, H1–H4; hardware stage |
| `reports/phase4.py` | `pfo-phase4`: cache per instance (resumable, class-parallel), report, CSVs, exit gate |

Checks while building (synthetic instances): compiled energy = true objective to 1e-16 on every feasible state;
the constraint term is zero exactly on feasible states; Ising form and quadratization exact on all states;
SCIP = brute force; numpy and Qiskit statevectors identical; XY mixer keeps every sample at cardinality K.

## 3. Results

### 3.1 Tests and CI

```
ruff / mypy (66 files)          -> clean
pytest tests                    -> 272 passed, 21 skipped (need data); real-data job: leakage 30 passed, Phase 4 17 passed
CI (Linux, Windows tasks.ps1, Docker) -> green, incl. pfo-phase4 smoke on both OSes
```

New tests (`tests/unit/test_phase4_quantum.py`, `tests/leakage/test_phase4_leakage.py`): compiled energy = true
objective on all feasible states for P1–P4; constraint zero exactly on feasible states; Ising form exact on a
quartic instance; quadratization keeps every energy and the minimum; SCIP = brute force; heuristics return the
original variables; post-processing repairs and reaches the optimum; native polynomial SA on a HUBO; numpy QAOA
= Qiskit statevector; XY mixer keeps the cardinality; VQA / BF-DCQO run; pre-registration hash independent of
line endings; deterministic instance library; TTS99 and Holm; an end-to-end instance; hardware not run without
credentials; instance dates before the holdout, and a holdout date is refused.

### 3.2 The run

Instances (`artifacts/real/instances.csv`): all real (global universe, 152 names, top names by trailing traded
value on 2019-06-28 and 2023-06-30) except P1 N = 250, which is synthetic (more names than the universe has).
SCIP proved the optimum on 24 of 36 instances within 120 s. It hit the time limit on P1 N = 250 (3–4 % gap), P2 N ≥ 50,
P3 N = 20 (5–11 %) and P4 N ≥ 20. There, the best known value is the best of SCIP and all solvers, and no solver
ever beat a proven optimum. Compute: 5,520 runs, 2.3 CPU-hours in the solvers and 2.2 CPU-hours in
post-processing. P3 alone took 4 h on 4 cores, because the 4th-moment terms are dense (102,090 terms at N = 20,
quadratized to 820 variables).

Main results (`artifacts/real/report.md`; raw gap = best feasible raw sample vs the best known value, median over
instances of the per-instance median over 30 seeds; 1000 % = no feasible sample):

| Class | SA | Tabu | SB | native poly-SA | random | post-processed (all) |
|---|---|---|---|---|---|---|
| P1 cardinality (10 inst.) | 9.0 % | **0.0 %** | 11.9 % | – | 1000 % | 0 % |
| P2 MV + turnover (10) | 29.9 % | 80.7 % | **22.7 %** | – | 706 % | 0 % |
| P3 higher moments (8) | 1000 % | 591 % | 1000 % | **35.8 %** | 46.8 % | 0 % |
| P4 non-linear impact (8) | **105.6 %** | 148.0 % | 121.5 % | 186.7 % | 853 % | 0 % |

The gate-model simulators only fit the smallest size of each class (≤ 16 qubits: P1 N = 10, P2 N = 6, P3 N = 8,
P4 N = 5). On those 8 instances (hit = raw gap ≤ 0.1 %, mean over instances and seeds):

| Class (qubits) | SA | Tabu | SB | poly-SA | random | QAOA | XY-QAOA | CVaR-VQA | BF-DCQO (open) |
|---|---|---|---|---|---|---|---|---|---|
| P1 (10) | 0.93 | 0.98 | 1.00 | – | 0.62 | 1.00 | 1.00 | 1.00 | 1.00 |
| P2 (12) | 0.87 | 0.03 | 1.00 | – | 0.40 | 0.38 | – | 1.00 | 0.87 |
| P3 (16) | 0.02 | 0.03 | 0.00 | 0.03 | 0.05 | 0.05 | – | 0.88 | 0.93 |
| P4 (15) | 0.13 | 0.05 | 0.88 | 0.18 | 0.07 | 0.07 | – | 0.98 | 0.35 |

### 3.3 Hypotheses (pre-registered)

| | Result | Evidence |
|---|---|---|
| H1 — nothing beats SA on P1/P2 | **supported** | 13 one-sided tests vs SA, none significant after Holm. Tabu is better on P1 before correction (p = 0.008, Holm 0.20). |
| H2 — native HUBO no worse than quadratized | **rejected** (mixed) | P3: native poly-SA 35.8 % on 28 variables vs SA on the quadratized QUBO 1000 % on 414 variables; quadratization destroys feasibility. P4: native is *worse*, 186.7 % vs 165.0 % (p = 0.031, 6 pairs). P4's quartic terms are per asset and quadratize cheaply (40 vs 30 variables). |
| H3 — post-processing closes the gap | **supported** | Repair + lot moves reach the best known value from every solver, including random sampling. The median share of the gap closed is 100 % for all nine solvers. |
| H4 — XY mixer more feasible than penalty QAOA (P1) | **supported** | Feasible-sample rate 1.00 vs 0.40 over 60 paired runs (p = 8e-12). |

### 3.4 What it means (RQ3)

* **No quantum or quantum-inspired advantage on the problems that matter in this project.** On the QUBO
  classes, classical SA/Tabu/SB are as good as anything; on every class, the classical exact solver (SCIP) proves the
  optimum at the sizes a simulator or today's hardware can hold. Classical post-processing alone reaches the best
  known value from *random* samples, so raw-sample quality is the only place a quantum solver could add value.
* **Where the quantum-style algorithms look good, the comparison favours them.** On the ≤ 16-qubit P3/P4
  instances, CVaR-VQA and the open BF-DCQO approximation hit the optimum far more often than the penalty-based
  classical heuristics. These are significant against the random-sampling control (Fisher p < 0.05). But they run
  on an exact, noise-free simulator with infinite-shot angle optimisation; at 16 qubits, brute force enumerates
  the whole space in milliseconds; and the classical losers fail mainly because the budget is a penalty, so every
  single-bit move breaks it. This is evidence about *algorithm design* (cardinality-preserving mixers, CVaR
  objectives, bias fields), not about speed-up.
* **Encoding matters more than the solver.** Higher-order terms (P3) are hostile to QUBO solvers once quadratized
  (414–820 variables, penalties that swamp the objective). A native higher-order sampler stays feasible.
  Constraint-preserving mixers (H4) remove the penalty problem for gate-model solvers.
* **Circuits are far from hardware-ready for P3.** A p = 2 QAOA for P3 N = 8 (16 qubits, 2,516 Pauli terms) has
  depth 25,471 and 12,316 two-qubit gates, even with all-to-all connectivity. P1/P2/P4 at the same size need
  180–460 two-qubit gates. The pre-registered hardware gate (depth ≤ 2,000) would admit only those.

### 3.5 Workflow notes

* The first run (46806168322) computed everything. Its aggregate job looked for the results in the wrong folder
  (artifacts are stored relative to `reports/phase4`), so the gate step failed. Fix: download into
  `reports/phase4`. P3 was also split into four shards, so that no job nears the 6 h limit.
* The aggregate was re-run (46841127702) with `reuse_run_id`: it reuses the **same curated data and the cached
  per-instance results**, so nothing was recomputed and nothing was selected after seeing results. Cached results
  are matched by instance name, because the content digests of the dense co-moment tensors differ in the last bits
  between runner CPUs (BLAS reductions).
* A fresh download changes the last digits of adjusted prices. A rerun from scratch therefore builds numerically
  slightly different instances; the pre-registered results are the ones stored here (instances in
  `artifacts/real/instances/*.npz`).

## 4. Open items

* **Hardware**: not run (no credentials in the repository). The adapters, budgets and gates are in place; the
  runs happen when `QISKIT_IBM_TOKEN` / `DWAVE_API_TOKEN` are added as secrets or set locally (how-to §5).
* **P5 (QOBLIB)** deferred, as pre-registered.
* Gate-model solvers are simulated exactly (≤ 16 qubits, noise-free angle optimisation); their results are an
  upper bound for hardware.
