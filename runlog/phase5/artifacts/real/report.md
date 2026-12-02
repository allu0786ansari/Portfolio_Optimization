# Phase 5 report - Solver Router (RQ4)

Pre-registration `config/router_prereg.json` SHA-256 `beb7c9eed2d8fe2b…`; 240 training and 120 held-out instances; candidates: scip, sa, tabu, sb, poly_sa_native, qaoa, xy_qaoa, cvar_vqa, bf_dcqo_open; generated 2026-12-02T10:41:31+00:00.

## Exit gate

* Router regret target met on held-out instances: **PASS** (prereg sha256 beb7c9eed2d8; median regret 0.000% (<= 0.5%); within 1 % 100.0% (>= 95%); infeasible 0; CPU 0.45 s vs race-all 9.40 s; online check: 20/20 feasible; instances before holdout, train before held-out).

Targets (learned policy, deployed): median regret <= 0.5%, >= 95% of instances within 1 %, 0 infeasible outputs, mean CPU cost below race-all.

## Deployed router (certificate + polish + safety net)

| Policy | Median regret | 95 % CI | Mean | P90 | Within 1 % | Infeasible | Mean CPU s | Median / P95 latency s | Most chosen |
|---|---|---|---|---|---|---|---|---|---|
| learned | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 0.45 | 0.37 / 1.47 | tabu 50, sa 48, bf_dcqo_open 12, scip 10 |
| learned_top2 | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 1.36 | 0.56 / 2.50 | sa 101, tabu 84, scip 28, sb 15 |
| race_all | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 9.40 | 8.00 / 10.09 | scip 120, sa 120, tabu 120, sb 120 |
| single_best | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 0.65 | 0.52 / 1.47 | tabu 120 |
| cheapest | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 0.67 | 0.37 / 2.18 | sa 120 |
| safety_net_only | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 0.01 | 0.01 / 0.04 | safety_net 120 |
| oracle | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 4.51 | 1.79 / 10.06 | scip 98, sa 22 |

Learned vs single best (tabu), one-sided Wilcoxon on per-instance regret: p = 1 over 120 instances.

## Selection quality alone (raw certified samples, no polish, no safety net)

| Policy | Median regret | 95 % CI | Mean | P90 | Within 1 % | Infeasible | Mean CPU s | Median / P95 latency s | Most chosen |
|---|---|---|---|---|---|---|---|---|---|
| learned | 0.000% | [0.000%, 0.000%] | 7.679% | 7.664% | 78.3% | 0 | 5.05 | 3.92 / 10.07 | scip 93, tabu 15, bf_dcqo_open 12 |
| learned_top2 | 0.000% | [0.000%, 0.000%] | 7.438% | 6.019% | 82.5% | 0 | 6.28 | 7.98 / 10.07 | scip 118, tabu 62, sb 24, bf_dcqo_open 20 |
| race_all | 0.000% | [0.000%, 0.000%] | 6.918% | 6.019% | 82.5% | 0 | 8.84 | 7.98 / 10.07 | scip 120, sa 120, tabu 120, sb 120 |
| single_best | 0.000% | [0.000%, 0.000%] | 7.438% | 6.019% | 82.5% | 0 | 5.59 | 7.98 / 10.07 | scip 120 |
| cheapest | 62.002% | [47.360%, 82.641%] | 418.222% | 803.877% | 5.0% | 3 | 0.49 | 0.28 / 1.22 | sa 120 |
| oracle | 0.000% | [0.000%, 0.000%] | 6.918% | 6.019% | 82.5% | 0 | 5.50 | 7.42 / 10.05 | scip 114, tabu 3, sb 3 |

Learned vs single best (scip), one-sided Wilcoxon on per-instance regret: p = 0.975 over 120 instances.

## By class (deployed, learned policy)

| Class | Instances | Median regret | Within 1 % | Mean CPU s | Race-all CPU s |
|---|---|---|---|---|---|
| P1 | 30 | 0.000% | 100.0% | 0.35 | 4.80 |
| P2 | 30 | 0.000% | 100.0% | 0.38 | 8.59 |
| P3 | 30 | 0.000% | 100.0% | 0.78 | 13.01 |
| P4 | 30 | 0.000% | 100.0% | 0.29 | 11.18 |

## Per-solver results on the held-out set (polished gap to the per-instance best)

| Solver | Instances | Median gap | Best on | Median raw gap | Median seconds |
|---|---|---|---|---|---|
| bf_dcqo_open | 20 | 0.000% | 100% | 0.000% | 0.08 |
| cvar_vqa | 20 | 0.000% | 100% | 0.000% | 1.06 |
| poly_sa_native | 53 | 0.000% | 100% | 70.935% | 1.09 |
| qaoa | 20 | 0.000% | 100% | 0.000% | 0.64 |
| sa | 120 | 0.000% | 100% | 62.002% | 0.37 |
| safety_net | 120 | 0.000% | 100% | 0.000% | 0.01 |
| sb | 120 | 0.000% | 100% | 544.073% | 0.75 |
| scip | 120 | 0.000% | 99% | 0.000% | 8.00 |
| tabu | 120 | 0.000% | 100% | 35.435% | 0.52 |
| xy_qaoa | 6 | 0.000% | 100% | 0.000% | 0.83 |

## Online check (real router, learned policy, parallel candidates)

20 held-out instances: 20 feasible, decision = offline top choice on 100%, fallback used 0 times, latency median 0.43 s / max 3.95 s.

Thompson-sampling shadow: 5 decisions logged, 5 agree with the deployed choice.

## Reading this report

* Regret = (certified objective of the policy's answer - best certified objective of any solver on that instance) / |best|. The best is taken over every candidate plus the safety net, all polished.
* *Deployed* is what the service returns. *Raw* removes polishing and the safety net, to show how much the choice of solver matters by itself.
* CPU seconds add up every solver run for a request (racing pays for all of them); latency is the slowest run (parallel execution).
* Training instances end before the held-out ones start; both end before the locked holdout (2025-12-01).
