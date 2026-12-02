# Phase 5 report - Solver Router (RQ4)

Pre-registration `config/router_prereg.json` SHA-256 `beb7c9eed2d8fe2b…`; 240 training and 120 held-out instances; candidates: scip, sa, tabu, sb, poly_sa_native, qaoa, xy_qaoa, cvar_vqa, bf_dcqo_open; generated 2026-12-02T12:49:22+00:00.

## Exit gate

* Router regret target met on held-out instances: **PASS** (prereg sha256 beb7c9eed2d8; median regret 0.000% (<= 0.5%); within 1 % 100.0% (>= 95%); infeasible 0; CPU 0.45 s vs race-all 9.34 s; online check: 20/20 feasible; instances before holdout, train before held-out).

Targets (learned policy, deployed): median regret <= 0.5%, >= 95% of instances within 1 %, 0 infeasible outputs, mean CPU cost below race-all.

## Deployed router (certificate + polish + safety net)

| Policy | Median regret | 95 % CI | Mean | P90 | Within 1 % | Infeasible | Mean CPU s | Median / P95 latency s | Most chosen |
|---|---|---|---|---|---|---|---|---|---|
| learned | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 0.45 | 0.35 / 1.31 | tabu 50, sa 45, scip 13, bf_dcqo_open 12 |
| learned_top2 | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 1.51 | 0.56 / 2.37 | sa 98, tabu 87, scip 29, sb 14 |
| race_all | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 9.34 | 7.31 / 10.09 | scip 120, sa 120, tabu 120, sb 120 |
| single_best | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 0.64 | 0.53 / 1.31 | tabu 120 |
| cheapest | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 0.64 | 0.35 / 2.02 | sa 120 |
| safety_net_only | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 0.01 | 0.01 / 0.04 | safety_net 120 |
| oracle | 0.000% | [0.000%, 0.000%] | 0.000% | 0.000% | 100.0% | 0 | 3.99 | 1.15 / 10.05 | scip 92, sa 28 |

Learned vs single best (tabu), one-sided Wilcoxon on per-instance regret: p = 1 over 120 instances.

## Selection quality alone (raw certified samples, no polish, no safety net)

| Policy | Median regret | 95 % CI | Mean | P90 | Within 1 % | Infeasible | Mean CPU s | Median / P95 latency s | Most chosen |
|---|---|---|---|---|---|---|---|---|---|
| learned | 0.000% | [0.000%, 0.000%] | 2.759% | 3.972% | 79.2% | 0 | 5.00 | 3.44 / 10.06 | scip 92, tabu 16, bf_dcqo_open 12 |
| learned_top2 | 0.000% | [0.000%, 0.000%] | 2.518% | 2.773% | 83.3% | 0 | 6.43 | 7.29 / 10.07 | scip 118, tabu 59, sb 23, bf_dcqo_open 20 |
| race_all | 0.000% | [0.000%, 0.000%] | 2.518% | 2.773% | 83.3% | 0 | 8.82 | 7.29 / 10.07 | scip 120, sa 120, tabu 120, sb 120 |
| single_best | 0.000% | [0.000%, 0.000%] | 2.518% | 2.773% | 83.3% | 0 | 5.55 | 7.29 / 10.07 | scip 120 |
| cheapest | 63.967% | [48.406%, 82.676%] | 428.783% | 815.472% | 5.0% | 4 | 0.48 | 0.28 / 1.20 | sa 120 |
| oracle | 0.000% | [0.000%, 0.000%] | 2.518% | 2.773% | 83.3% | 0 | 5.55 | 7.29 / 10.07 | scip 118, sb 2 |

Learned vs single best (scip), one-sided Wilcoxon on per-instance regret: p = 0.989 over 120 instances.

## By class (deployed, learned policy)

| Class | Instances | Median regret | Within 1 % | Mean CPU s | Race-all CPU s |
|---|---|---|---|---|---|
| P1 | 30 | 0.000% | 100.0% | 0.36 | 4.82 |
| P2 | 30 | 0.000% | 100.0% | 0.38 | 8.51 |
| P3 | 30 | 0.000% | 100.0% | 0.77 | 12.87 |
| P4 | 30 | 0.000% | 100.0% | 0.29 | 11.18 |

## Per-solver results on the held-out set (polished gap to the per-instance best)

| Solver | Instances | Median gap | Best on | Median raw gap | Median seconds |
|---|---|---|---|---|---|
| bf_dcqo_open | 20 | 0.000% | 100% | 0.000% | 0.08 |
| cvar_vqa | 20 | 0.000% | 100% | 0.000% | 1.06 |
| poly_sa_native | 53 | 0.000% | 100% | 70.935% | 1.13 |
| qaoa | 20 | 0.000% | 100% | 0.726% | 0.60 |
| sa | 120 | 0.000% | 100% | 63.967% | 0.35 |
| safety_net | 120 | 0.000% | 100% | 0.000% | 0.01 |
| sb | 120 | 0.000% | 100% | 462.907% | 0.80 |
| scip | 120 | 0.000% | 99% | 0.000% | 7.31 |
| tabu | 120 | 0.000% | 100% | 35.435% | 0.53 |
| xy_qaoa | 6 | 0.000% | 100% | 0.000% | 0.82 |

## Online check (real router, learned policy, parallel candidates)

20 held-out instances: 20 feasible, decision = offline top choice on 100%, fallback used 4 times, latency median 0.46 s / max 4.02 s.

Thompson-sampling shadow: 5 decisions logged, 5 agree with the deployed choice.

## Reading this report

* Regret = (certified objective of the policy's answer - best certified objective of any solver on that instance) / |best|. The best is taken over every candidate plus the safety net, all polished.
* *Deployed* is what the service returns. *Raw* removes polishing and the safety net, to show how much the choice of solver matters by itself.
* CPU seconds add up every solver run for a request (racing pays for all of them); latency is the slowest run (parallel execution).
* Training instances end before the held-out ones start; both end before the locked holdout (2025-12-01).
