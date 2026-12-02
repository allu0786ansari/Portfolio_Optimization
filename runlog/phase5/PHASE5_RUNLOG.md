# Phase 5 runlog — Solver Router (proposal Weeks 15–16)

| | |
|---|---|
| Branch | `phase5` (from `main` @ `3c4d24f`, after the Phase 4 merge) |
| Dates | 2026-12-02 |
| Exit gate (proposal §12) | *Router regret target met on held-out instances* |
| Result | **PASS on real instances**: learned router, deployed configuration: median regret 0.000 %, 100 % of 120 held-out instances within 1 %, 0 infeasible answers, mean CPU 0.45 s vs 9.34 s for racing every solver; online check 20/20 feasible. Workflow run [46881448126](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46881448126) (re-run after the selector fix in §2.1; the first run 46860190438 also passed); [report](artifacts/real/report.md) |
| How to run | [`PHASE5_HOW_TO_RUN.md`](PHASE5_HOW_TO_RUN.md) |
| Merged | 2026-12-02, after the user's local Windows run (`phase5-smoke` and `phase5-report --quick` on real data: exit gate PASS, after the selector fix) |

## 0. Pre-registration

`config/router_prereg.json` (SHA-256 `beb7c9eed2d8fe2bb4594d438067c137869b59985f4561253859cd248d77cc9a`) was committed
with the code (commit `ed6b1e9`), before the evaluation ran on real data. It fixes:

* **RQ4 targets** for the learned policy in its deployed configuration:
  * median regret ≤ 0.5 %;
  * ≥ 95 % of held-out instances within 1 %;
  * zero infeasible answers;
  * mean CPU cost below racing every solver.
* **Split by date:**
  * 240 training instances from month-ends 2011-06 → 2018-12;
  * 120 held-out instances from 2019-01 → 2025-10, all before the locked holdout;
  * 60 + 30 per class P1–P4, with random sizes and parameters (cardinality, bits, turnover, risk aversion, impact);
  * 75 % real global-universe windows, 25 % synthetic.
* **Candidates:** SCIP (10 s), SA, Tabu, SB, native polynomial SA, QAOA, XY-QAOA, CVaR-VQA and BF-DCQO (open). The
  Phase 4 parameters are reused. One seed per instance and solver.
* **Utility:** U = −E[gap] − 0.001·E[seconds] − 0.01·E[USD], with an SLA of 30 s.
* **Learned model:** quantile GBMs (q = 0.5, 0.9) of log-gap and log-time per solver. A 20-model bootstrap gives
  the Thompson shadow (5 % of decisions).
* **Policies compared:** learned, learned top-2, race-all, single best, cheapest, safety net only, oracle.
* **Secondary analysis:** the raw (no polish) analysis.

## 1. What was built

| Module | What it does |
|---|---|
| `router/problem.py` | `PortfolioProblem` (pydantic v2, schema `pfo.problem/1`). Covers continuous MV and the discrete classes P1–P4. Validates sizes, budget, cardinality and encodable lots. `SLA` and `Provenance`. Lossless round trip to the Phase 4 `PortfolioIR` |
| `router/certificate.py` | Independent float64 certificate. Bitstrings are decoded to lots and checked for binary values, budget, cardinality and caps, then re-scored with the weight-space objective. Weights are checked for budget and bounds. A solver's own number is never used |
| `router/features.py` | The 15 pre-registered instance features (class, size, degree, terms, density, bits, cardinality ratio, cond(Σ), mean correlation, μ dispersion, penalty scale) |
| `router/adapters.py` | Adapter protocol (`capabilities`, `estimate`, `solve`). Adapters: SCIP, the Phase 4 samplers, convex Clarabel / OSQP / SCS / HiGHS for class MV (with projection onto the box-simplex), and D-Wave QPU / hybrid CQM (available only with `DWAVE_API_TOKEN`) |
| `router/selector.py` | The learned selector: quantile GBMs per solver, utility ranking with the SLA, a bootstrap Thompson shadow, and persistence (`selector.joblib` + metadata) |
| `router/router.py` | `Router.solve`. Selection by policy, then candidates in parallel threads under the time budget. Each candidate goes through certificate → polish (top 10 samples, repair + lot moves) → best certified answer. The safety net (greedy repair + lot moves, milliseconds) always runs. Also: per-adapter circuit breaker (3 failures, 5 min cool-down), monthly USD budget guard per paid provider, provenance (seed, policy, selector version, schema), timings |
| `router/service.py` | FastAPI: `POST /v2/optimize` (inline problem or `problem_ref`; `solver = auto | <name>`; 200 sync for ≤ 10 s budgets, otherwise 202 + job), `GET /v2/jobs/{id}`, `GET /v2/solvers`, `GET /v2/leaderboard`, `/health`, `/ready`. Uses an `X-API-Key` (no default key). Started with `pfo-router-serve` |
| `router/benchmark.py`, `reports/phase5.py` | Instance sampling, the solver × instance matrix (cached per instance), single-best-solver selection, offline policy evaluation (deployed and raw), bootstrap CIs, Wilcoxon, the online check, and the exit gate |

Tests (`tests/unit/test_phase5_router.py`, `tests/leakage/test_phase5_leakage.py`):

- IR round trip and validation errors;
- certificate re-scoring and rejections (non-binary, wrong length, budget, bounds);
- race returns the brute-force optimum with a bound gap;
- the safety net answers when every candidate is infeasible;
- the circuit breaker opens, and the budget guard blocks a paid adapter;
- unknown pinned solver;
- continuous MV equals a direct Clarabel solve;
- selector ranking obeys utility and SLA, and persists;
- end-to-end matrix and offline evaluation (oracle regret 0);
- service: auth (503 / 401), sync 200, async 202 + poll, path traversal → 404, unknown solver → 422;
- split dates ordered and before the holdout.

## 2. Results (real data)

Environment: GitHub Actions, Ubuntu, Python 3.12, 4 workers. Fresh download, then 360 instances (77 % real) in
16 min of matrix, 0.9 CPU-hours of solving. The leakage suite passed (35) and the Phase 5 tests passed (11). The
service smoke test passed with the trained selector: `/ready` reported 15 adapters, an inline P2 problem returned
200 feasible, and the leaderboard has 31 rows.

**Deployed router (certificate + polish + safety net), 120 held-out instances:**

| Policy | Median regret | Within 1 % | Infeasible | Mean CPU s | Median / P95 latency s |
|---|---|---|---|---|---|
| **learned** | **0.000 %** | **100 %** | **0** | **0.45** | 0.35 / 1.31 |
| learned top-2 | 0.000 % | 100 % | 0 | 1.51 | 0.56 / 2.37 |
| race-all | 0.000 % | 100 % | 0 | 9.34 | 7.31 / 10.09 |
| single best (Tabu) | 0.000 % | 100 % | 0 | 0.64 | 0.53 / 1.31 |
| cheapest (SA) | 0.000 % | 100 % | 0 | 0.64 | 0.35 / 2.02 |
| safety net only | 0.000 % | 100 % | 0 | 0.01 | 0.01 / 0.04 |

**Selection on its own (raw certified samples, no polish, no safety net):**

| Policy | Mean regret | Within 1 % | Infeasible | Mean CPU s |
|---|---|---|---|---|
| learned (mostly SCIP, Tabu, BF-DCQO on small instances) | 2.8 % | 79.2 % | 0 | 5.00 |
| single best (SCIP) | 2.5 % | 83.3 % | 0 | 5.55 |
| race-all | 2.5 % | 83.3 % | 0 | 8.82 |
| cheapest (SA) | 429 % | 5.0 % | 4 | 0.48 |
| oracle (best raw solver) | 2.5 % | 83.3 % | 0 | 5.55 |

The online check ran the real router (parallel threads, learned policy) on 20 held-out instances. All 20 answers
were feasible, and the decision matched the offline top choice 100 % of the time. On 4 of them the safety net's answer was
strictly better than the chosen solver's. Latency: median 0.46 s, max 4.02 s.

### 2.1 Fix after the user's local run

The user's quick run on real data (Windows, 2026-12-02) crashed in `Selector.fit` with `ZeroDivisionError`.
XY-QAOA (P1 with ≤ 16 qubits only) had one or two training rows. With 80 % subsampling, a gradient-boosting
stage then had an empty out-of-bag set. Fix:

- solvers with fewer than 8 training rows get a constant quantile forecast;
- subsampling is used only with ≥ 20 rows;
- a regression test covers 1-row and 12-row solvers.

In the full run only XY-QAOA (5 rows) is affected, and it is never chosen. The evaluation was re-run on GitHub with
the fixed code: still PASS, with the numbers above. The deployed results are unchanged, and the raw-mode means moved
because a fresh download changes the instances slightly.

## 3. What it means (RQ4)

* **Target met.** The learned router answers within 0 % median regret on every held-out instance, never returns an
  infeasible portfolio, and uses 95 % less CPU than racing every solver (0.45 s vs 9.34 s).
* **But the selection is not what bounds the regret.** The classical certificate + polish + safety net does that.
  The safety net alone (greedy repair + lot moves, about 10 ms) reaches the per-instance best on all 120 held-out
  instances. This is the router-level form of Phase 4's H3: at these sizes, local search in lot space solves the
  problems. The learned policy adds a cost (0.45 s) without adding quality. A cost-aware deployment could
  serve the safety net and race only when it is not certified optimal (e.g. a bound gap from SCIP).
* **Raw selection quality is close to the best fixed choice, not better.** Without polish, the learned selector
  mostly picks SCIP. It is within 1 % on 79 % of instances, against 83 % for always-SCIP (Wilcoxon p = 0.99 for
  "learned better"). Nothing in the raw matrix beats SCIP-then-polish, so there is little to learn. Gate-model
  simulators are only capable on the smallest instances, where they tie with everything else.
* **Engineering value.** The router guarantees provenance and a certified, feasible answer for every request,
  including when solvers fail (breaker) or cost money (budget guard). That is the contract Phase 6 serves.

## 4. Open items

* Strategy-level champion / challenger promotion (DSR ≥ 0.95, paired p < 0.05, ≥ 5 % Sharpe uplift) is applied to
  paper trading in Phase 6, as pre-registered.
* Hardware adapters stay unavailable without credentials. The adapters for Gurobi, MOSEK and OR-Tools CP-SAT (proposal
  list) are not included: they need licences, or are not in the lock file, and the evaluation shows no gap they
  would close.
