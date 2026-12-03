# Quantum and quantum-inspired solvers for discrete portfolio problems: a pre-registered benchmark on real market data

*Draft benchmark paper — Portfolio Optimization Engine v2, Phase 4 (RQ3) and Phase 5 (RQ4).*
*All numbers come from `runlog/phase4/artifacts/real/` and `runlog/phase5/artifacts/real/`; the protocol is
`config/quantum_prereg.json` (SHA-256 `24e3e187d56cb929…`), committed before the runs.*

## Abstract

We benchmark gate-model quantum algorithms (QAOA, XY-mixer QAOA, CVaR-VQA, bias-field digitised
counterdiabatic optimisation) on noiseless simulators, quantum-inspired heuristics (simulated annealing, tabu
search, simulated bifurcation, native polynomial annealing) and an exact MIP baseline (SCIP) on four classes of
discrete portfolio problems built from real global equity data: cardinality-constrained mean-variance (P1),
integer lots with turnover (P2), mean-variance-skewness-kurtosis (P3, a degree-4 HUBO) and non-linear market
impact (P4, degree 3). On 36 instances × 30 seeds, no quantum or quantum-inspired solver beat simulated annealing
on the QUBO classes (H1 supported); classical post-processing closed essentially all gaps, including those of
uniform random sampling (H3 supported), so solution quality after post-processing carries no information about
the sampler; native higher-order encodings helped strongly on P3 but not on P4 (H2 rejected as stated); and the
XY mixer delivered feasible samples where penalty QAOA did not (H4 supported). Gate-model simulators were
limited to ≤ 16 qubits, where SCIP proves optimality within seconds. A learned solver router trained on these
solvers matches the best solver per instance at about a twentieth of the CPU cost of racing all of them — but a cheap
classical safety net alone does as well on our held-out instances. We find no evidence of a practical quantum
advantage for these problems at these sizes, and we release the instances, protocol and code.

## 1. Introduction

Discrete portfolio problems — cardinality limits, minimum lots, transaction-cost non-linearities, higher moments —
are NP-hard in general and are a frequent showcase for quantum optimisation. Published comparisons often differ
in budgets, baselines and post-processing, which makes the source of reported quality hard to attribute. We fix
those choices in a pre-registration, use real market inputs, include a random-sampling control to measure the
contribution of the sampler separately from post-processing, and report every planned comparison with
Holm-adjusted p-values.

## 2. Problems

All classes are compiled from one solver-independent IR (`pfo.quantum.ir`) into QUBO/HUBO energies and an exact
SCIP model of the same encoding (ADR-01).

| Class | Objective / constraints | Encoding | Degree |
|---|---|---|---|
| P1 | mean-variance, select exactly *k* of *N* names, equal weight | binary selection | 2 |
| P2 | mean-variance with integer lots and turnover penalty κ from 1/N | binary lots (2 bits) | 2 |
| P3 | mean − variance + skewness − kurtosis (single-factor co-moments, shrunk) | binary lots (2 bits) | 4 |
| P4 | mean-variance with power-law market impact η | binary lots (3 bits, 2 lots/asset) | 3 |

Budget equality is enforced by a quadratic penalty *A*; the pre-registered rule sets *A* from the objective's
coefficient mass and tunes it over {1, 0.3, 0.1}× on separate tuning seeds.

## 3. Instances

Universe C (global, USD) on two month-ends before the locked holdout (2019-06-28, 2023-06-30): names with a full
252-session window ranked by traded value; μ = trailing mean shrunk 50 % to the cross-section, Σ = Ledoit-Wolf.
Sizes: P1 N ∈ {10, 20, 50, 100, 250}, P2 N ∈ {6 … 100}, P3 N ∈ {8, 12, 16, 20}, P4 N ∈ {5, 10, 20, 50};
2 instances per size (36 in total); sizes above the available names (P1 N = 250) use a seeded 5-factor synthetic
model. SCIP (120 s) proved optimality on 24 of 36 instances; elsewhere the best known value is the best of SCIP's
incumbent and all solvers' samples.

## 4. Solvers and budgets

| Family | Solvers | Budget per run |
|---|---|---|
| Exact | SCIP (pyscipopt) | 120 s, brute-force cross-check ≤ 20 variables |
| Classical heuristics | SA (100 reads × 1000 sweeps), tabu (10 reads, 50 ms), simulated bifurcation (128 agents, 5000 steps), polynomial SA on native HUBO (64 × 300) | fixed reads |
| Gate-model, simulated | QAOA p = 2 (CVaR α = 0.2), XY-QAOA p = 2 (Dicke start, P1), CVaR-VQA (2 reps, α = 0.1), BF-DCQO (5 iterations × 3 steps) | 1024 shots, ≤ 16 qubits |
| Control | uniform random sampling | 1024 reads |

Hardware back-ends (D-Wave, IBM) are implemented but were not run: no credentials were provided.
Post-processing for every solver: the 10 best samples are repaired to the budget and improved by a lot-moving
local search.

## 5. Metrics and tests

Raw optimality gap (median over 30 seeds, then over instances; capped at 1000 % for runs without a feasible
sample), gap after post-processing, probability of hitting the best known value within 0.1 %, feasible-sample rate,
wall time and time-to-solution at 99 % (TTS99). Paired one-sided Wilcoxon tests of each solver against SA with
Holm correction over all tests; Fisher tests of raw hit rates against the random control.

## 6. Results

### 6.1 Solution quality by class

Median raw gap (95 % bootstrap CI) — full table in `runlog/phase4/artifacts/real/report.md`:

| Class | Best classical heuristic | Gate-model simulators (≤ 16 qubits) | Random control |
|---|---|---|---|
| P1 | tabu 0.00 % [0.00, 0.00] (10 inst.) | QAOA, XY-QAOA, CVaR-VQA, BF-DCQO 0.00 % (2 inst.) | 1000 % |
| P2 | SB 22.7 %, SA 29.9 % (10 inst.) | CVaR-VQA, BF-DCQO 0.00 %; QAOA 120 % (2 inst.) | 706 % |
| P3 | native poly-SA 35.8 % (8 inst.) | BF-DCQO, CVaR-VQA 0.00 %; QAOA 52.8 % (2 inst.) | 46.8 % |
| P4 | SA 106 % (8 inst.) | CVaR-VQA 0.00 %; BF-DCQO 160 %; QAOA 171 % (2 inst.) | 853 % |

After post-processing, **every solver, including random sampling, reaches a median gap of 0.00 % in every class.**

The gate-model rows cover only the two smallest instances per class (≤ 16 qubits), where SCIP proves optimality
in ≤ 4 s; they cannot be compared with the heuristics' rows, which include instances up to 200 variables.

### 6.2 Hypotheses

* **H1 — supported.** No solver had a lower median raw gap than SA on P1/P2 after Holm correction; the closest was
  tabu on P1 (median difference −9.0 percentage points, p = 0.0078, Holm p = 0.195). Only 6 of 13 comparisons had
  the ≥ 6 paired instances a Wilcoxon test needs to reach p < 0.05; the simulator comparisons are descriptive.
* **H2 — rejected as stated.** On P3, native polynomial SA (28 variables) reached 35.8 % where SA on the
  quadratised QUBO (414 variables) found no feasible sample (1000 %). On P4 the native solver was worse
  (186.7 % vs 165.0 %, p = 0.031): the degree-3 impact terms add few auxiliary variables (30 → 40), so
  quadratisation costs little there.
* **H3 — supported.** Post-processing closed a median 100 % of the gap for every solver. Gate-model simulators did
  hit the optimum more often than random sampling on the smallest instances (Fisher p < 0.05) — the samplers carry
  signal — but it is not visible after post-processing.
* **H4 — supported.** XY-QAOA's feasible-sample rate was 1.00 vs 0.40 for penalty QAOA on P1 (60 runs,
  p = 8.1 × 10⁻¹²), at the cost of much deeper circuits (depth 6059 vs 204, 1273 vs 180 two-qubit gates after
  transpilation to {rz, sx, x, cz}).

### 6.3 Resource estimates

Native P3 at N = 8 needs 16 qubits and 2516 Pauli terms; one QAOA layer pair transpiles to depth 25 471 with
12 316 two-qubit gates (all-to-all connectivity). Without error correction this is far beyond current coherence
budgets; with a heavy-hex layout it grows further.

### 6.4 From benchmark to service: the router (RQ4)

The Phase 5 router (`config/router_prereg.json`, SHA-256 `beb7c9eed2d8…`) learned, from 240 training instances
(2011–2018 month-ends), quantile models of each solver's gap and time, and chose per request. On 120 held-out
instances (2019–2025) the learned policy had median regret 0.000 %, 100 % of instances within 1 %, 0 infeasible
outputs, and 0.45 CPU-s per request against 9.34 s for racing every solver. The `safety_net_only` policy (a
classical relaxation with repair, ~0.01 s) also had median regret 0.000 %. The router's value on these instances is
therefore cost control and robustness, not quality.

## 7. Discussion

Three observations limit any claim of quantum advantage here: (i) the instances that fit a simulator are solved to
proven optimality by SCIP in seconds; (ii) classical post-processing erases differences between samplers,
including a random one, so end-to-end quality cannot be attributed to the sampler; (iii) at sizes where SCIP times
out (P2 N ≥ 50, P3 N = 20, P4 N ≥ 20), classical heuristics are the only competitors, and none of them is
consistently best — which is the case for a router rather than for a particular solver. Native higher-order
formulations are worthwhile when quadratisation inflates the problem (P3: 28 → 414 variables).

## 8. Limitations

Noiseless simulators only; ≤ 16 qubits for gate-model methods; two instances per size; single-factor
co-moments for P3; penalty tuning done with SA (which may favour SA-like samplers); wall-clock budgets measured
on GitHub-hosted runners (shared CPUs). A QOBLIB submission was planned but not made (see `docs/ACCEPTANCE.md`).

## 9. Reproducibility

```powershell
.\tasks.ps1 phase4-report      # full benchmark (hours, resumable); --quick ~5 min
.\tasks.ps1 phase5-report      # router evaluation
```

Instances are regenerated deterministically from the curated data and the pre-registration seed; per-instance
results are cached by instance name. The GitHub workflows `phase4-real-data.yml` and `phase5-real-data.yml`
reproduce the committed artifacts.

## References

See Appendix A of `Document/portfolio_optimization_proposal_v2.docx` (Stopfer & Wagner 2025; Lozano 2026;
Uotila et al. 2025; Romero et al. — Kipu Quantum BF-DCQO; and others).
