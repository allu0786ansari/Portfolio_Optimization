# Phase 7 report - one-time holdout validation

Pre-registration `config/validation_prereg.json` SHA-256 `610cb070d9622169…`; holdout 2025-12-01 -> 2026-11-30; source curated; generated 2026-12-02T19:52:36+00:00.

Unlock record: 2026-12-02T19:29:29+00:00, commit `fd00e378bc` (first and only unlock).

## Acceptance gate

* Validation executed against the pre-registration, integrity (V6) holds, every prediction evaluated: **PASS** (pre-registration 610cb070d962; V6 integrity holds; 5/6 predictions hold; all predictions evaluated).

## Predictions

| | Prediction | Result |
|---|---|---|
| V1 | RQ1 on the holdout: no strategy beats 1/N - Hansen SPA (all strategies vs 1/N) p >= 0.05 in every universe | **holds** - SPA p A 0.924, B 0.122, C 0.764 |
| V2 | No collapse: the holdout Sharpe of 1/N and of each universe's research-best strategy lies within the 5-95 % band of rolling 252-session Sharpe ratios of the same strategy in the research window | **does not hold** - outside the research band: A: min_var |
| V3 | RQ2 on the holdout: the RL allocator's daily returns correlate >= 0.95 with 1/N's (Phase 3: 0.989-0.998) | **holds** - RL vs 1/N correlation 0.995, 0.992, 0.993 |
| V4 | RQ4 on the holdout: the deployed learned router (selector trained in Phase 5, unchanged) on P1-P4 instances built on holdout month-ends meets the Phase 5 targets: median regret <= 0.5 %, >= 95 % within 1 %, 0 infeasible | **holds** - learned: median regret 0.000%, within 1 % 100.0%, infeasible 0 |
| V5 | Paper trading on the holdout: the champion (1/N) paper book tracks the backtest engine with daily correlation >= 0.99; alert counts are reported (the Phase 6 recalibration evidence) | **holds** - A: corr 1.000, B: corr 0.993 |
| V6 | Future independence (system-scale leakage test): every convex strategy's target weights on dates before the holdout are identical (max abs difference < 1e-9) whether the run sees the holdout or not | **holds** - convex strategies, max abs dw before the holdout A 0.0e+00, B 0.0e+00, C 0.0e+00; MIQP (time-limited, reported only) A 0.0e+00, B 0.0e+00, C 0.0e+00 |

## A - nifty (holdout 2025-12-01 -> 2026-11-30, 245 sessions)

| Strategy | Holdout Sharpe | 95 % CI | Research Sharpe | CAGR | Vol | MaxDD | vs 1/N monthly p |
|---|---|---|---|---|---|---|---|
| equal_weight | 0.28 | [-1.62, 2.34] | 0.85 | 3.2% | 15.5% | -14.6% | - |
| cvar_l2 | 0.22 | [-1.69, 2.28] | 0.86 | 2.2% | 15.4% | -14.1% | 0.442 |
| rl_allocator | 0.19 | [-1.74, 2.22] | 0.82 | 1.7% | 15.3% | -14.3% | 0.148 |
| risk_parity | 0.10 | [-1.91, 2.29] | 0.89 | 0.4% | 14.5% | -14.3% | 0.314 |
| hrp | 0.00 | [-2.05, 2.31] | 0.93 | -0.9% | 13.9% | -15.4% | 0.351 |
| robust_mvo_g5_d1 | -0.00 | [-2.02, 2.18] | 0.88 | -1.1% | 14.7% | -15.1% | 0.183 |
| rl_meta_allocator | -0.15 | [-2.31, 2.21] | 0.90 | -3.1% | 14.2% | -18.1% | 0.239 |
| min_var | -0.25 | [-2.65, 2.28] | 0.99 | -4.2% | 13.4% | -20.5% | 0.391 |
| mvo_g20 | -0.40 | [-2.76, 2.18] | 0.86 | -6.1% | 13.5% | -22.0% | 0.289 |
| black_litterman_g5 | -0.41 | [-2.68, 2.05] | 0.87 | -6.6% | 14.1% | -22.2% | 0.243 |
| mvo_g5 | -0.84 | [-2.99, 1.51] | 0.72 | -12.9% | 15.2% | -26.8% | 0.070 |
| miqp_k10 | -0.94 | [-3.05, 1.42] | 0.82 | -14.4% | 15.3% | -28.1% | 0.054 |

* SPA (all vs 1/N) p = **0.924**; holdout-best equal_weight deflated Sharpe 0.35.
* Holdout vs research distribution (5-95 % of rolling 1-year Sharpe): equal_weight 0.28 in [-0.51, 3.02] inside; min_var -0.25 in [-0.20, 2.56] OUTSIDE.
* RL allocator vs 1/N daily correlation 0.995; meta-allocator 0.961.

## B - sp500 (holdout 2025-12-01 -> 2026-11-30, 251 sessions)

| Strategy | Holdout Sharpe | 95 % CI | Research Sharpe | CAGR | Vol | MaxDD | vs 1/N monthly p |
|---|---|---|---|---|---|---|---|
| min_var | 1.36 | [-0.45, 3.45] | 0.69 | 14.3% | 10.2% | -6.9% | 0.868 |
| hrp | 1.32 | [-0.36, 3.14] | 0.83 | 14.0% | 10.3% | -6.8% | 0.844 |
| risk_parity | 1.20 | [-0.53, 3.25] | 0.90 | 13.5% | 11.1% | -8.1% | 0.813 |
| rl_allocator | 0.95 | [-0.67, 3.06] | 0.94 | 14.5% | 15.4% | -11.2% | 0.012 |
| rl_meta_allocator | 0.93 | [-0.72, 2.98] | 0.87 | 11.9% | 13.1% | -10.2% | 0.861 |
| mvo_g20 | 0.88 | [-1.12, 3.33] | 0.72 | 9.6% | 11.2% | -10.8% | 0.949 |
| black_litterman_g5 | 0.82 | [-0.86, 2.98] | 0.78 | 9.7% | 12.2% | -10.9% | 0.897 |
| robust_mvo_g5_d1 | 0.73 | [-0.93, 2.67] | 0.82 | 8.6% | 12.4% | -9.7% | 0.748 |
| equal_weight | 0.69 | [-0.92, 2.74] | 0.94 | 10.3% | 16.1% | -12.8% | - |
| miqp_k10 | 0.46 | [-1.57, 2.90] | 0.70 | 6.1% | 15.4% | -16.5% | 0.761 |
| mvo_g5 | 0.44 | [-1.48, 2.82] | 0.73 | 5.8% | 15.7% | -16.7% | 0.681 |
| cvar_l2 | 0.39 | [-1.22, 2.33] | 0.93 | 5.3% | 16.7% | -14.4% | 0.136 |

* SPA (all vs 1/N) p = **0.122**; holdout-best min_var deflated Sharpe 0.79.
* Holdout vs research distribution (5-95 % of rolling 1-year Sharpe): equal_weight 0.69 in [-0.56, 2.71] inside.
* RL allocator vs 1/N daily correlation 0.992; meta-allocator 0.972.

## C - global (holdout 2025-12-01 -> 2026-11-30, 259 sessions)

| Strategy | Holdout Sharpe | 95 % CI | Research Sharpe | CAGR | Vol | MaxDD | vs 1/N monthly p |
|---|---|---|---|---|---|---|---|
| rl_allocator | 0.65 | [-1.26, 2.62] | 0.96 | 7.2% | 11.8% | -12.9% | 0.441 |
| equal_weight | 0.60 | [-1.32, 2.59] | 0.98 | 6.7% | 11.9% | -13.2% | - |
| risk_parity | 0.34 | [-1.79, 2.45] | 0.96 | 2.9% | 9.9% | -12.6% | 0.540 |
| rl_meta_allocator | 0.30 | [-1.69, 2.34] | 0.92 | 2.6% | 10.5% | -12.7% | 0.366 |
| robust_mvo_g5_d1 | 0.26 | [-1.80, 2.36] | 0.89 | 2.2% | 10.5% | -12.8% | 0.283 |
| cvar_l2 | 0.23 | [-1.53, 2.02] | 0.93 | 2.2% | 13.3% | -12.3% | 0.222 |
| hrp | 0.12 | [-1.97, 2.27] | 0.93 | 0.7% | 9.9% | -12.6% | 0.430 |
| mvo_g20 | -0.13 | [-2.20, 1.92] | 0.77 | -1.7% | 9.7% | -11.1% | 0.456 |
| mvo_g5 | -0.22 | [-2.28, 1.88] | 0.64 | -3.1% | 11.2% | -13.4% | 0.336 |
| miqp_k10 | -0.28 | [-2.22, 1.68] | 0.57 | -3.8% | 11.3% | -13.1% | 0.322 |
| min_var | -0.39 | [-2.63, 1.82] | 0.89 | -3.9% | 9.2% | -14.2% | 0.408 |
| black_litterman_g5 | -0.49 | [-2.61, 1.52] | 0.75 | -5.5% | 10.5% | -17.7% | 0.077 |

* SPA (all vs 1/N) p = **0.764**; holdout-best rl_allocator deflated Sharpe 0.51.
* Holdout vs research distribution (5-95 % of rolling 1-year Sharpe): equal_weight 0.60 in [-0.64, 3.43] inside.
* RL allocator vs 1/N daily correlation 0.993; meta-allocator 0.966.

## Router on holdout instances (V4)

60 instances (75% real) on holdout month-ends; selector `router-selector/1` unchanged since Phase 5.

| Policy | Median regret | Within 1 % | Infeasible | Mean CPU s |
|---|---|---|---|---|
| learned | 0.000% | 100.0% | 0 | 0.39 |
| learned_top2 | 0.000% | 100.0% | 0 | 0.90 |
| race_all | 0.000% | 100.0% | 0 | 7.62 |
| single_best | 0.000% | 100.0% | 0 | 0.60 |
| cheapest | 0.000% | 100.0% | 0 | 0.42 |
| safety_net_only | 0.000% | 100.0% | 0 | 0.01 |
| oracle | 0.000% | 100.0% | 0 | 4.13 |

## Paper trading on the holdout (V5)

* A: paper 2.85% vs backtest engine 3.04%, daily correlation 1.000, tracking error 0.19% p.a.; alerts at 9/12 rebalances: {'DataDrift': 8, 'PredictionDrift': 6}.
* B: paper 13.77% vs backtest engine 10.93%, daily correlation 0.993, tracking error 1.86% p.a.; alerts at 6/12 rebalances: {'PredictionDrift': 4, 'DataDrift': 4}.

## Independent review checklist (automated items)

| Item | Status | Evidence |
|---|---|---|
| Holdout definition unchanged since the lock | pass | config/holdout.json sha256 00ee2fb3d573 |
| Validation pre-registered and hash-recorded | pass | config/validation_prereg.json sha256 610cb070d962 |
| Holdout unlocked once (or a labelled reproduction) | pass | unlocked 2026-12-02T19:29:29+00:00 at commit fd00e378bc |
| Future independence of decisions (V6, system-scale leakage test) | pass | A: max abs dw 0.0e+00; B: max abs dw 0.0e+00; C: max abs dw 0.0e+00 |
| Pipeline unchanged vs Phase 3 (same function, same settings) | pass | pfo.reports.phase3.simulate_universe; settings {'rl_timesteps': 20000, 'rl_seeds': 3, 'miqp_time': 20.0, 'n_boot': 2000, 'spa_boot': 2000} |
| Every holdout number comes from this run's artifacts | pass | summary.json, per-universe CSVs, ledgers |
| Costs included (commission + spread + impact) in every strategy return | pass | event engine, MarketImpactCostModel |
| Multiple testing addressed (SPA, DSR) | pass | Hansen SPA vs 1/N and deflated Sharpe of the holdout-best |

The manual items are signed in `docs/ACCEPTANCE.md`.
