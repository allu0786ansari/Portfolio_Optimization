# Phase 6 report - production stack (RQ5)

Source: curated; operations contract `config/operations.json` SHA-256 `2babb760a8215a18…`; generated 2026-12-02T15:02:31+00:00.

## Exit gate

* Load test meets SLOs; alert drills pass: **PASS** (load test meets SLOs (classical p50 12 ms, p99 71 ms; job status p99 12 ms; errors 0.00%); 8/8 drills pass; paper replay before holdout).

## Load test (API v2, open-loop Poisson arrivals)

Offered load 40 req/s for 60 s after a 5 s warm-up, 4 uvicorn worker(s) + 1 embedded job worker; throughput 40.0 req/s, error rate 0.00%.

| Request | n | p50 ms | p95 ms | p99 ms | max ms | SLO |
|---|---|---|---|---|---|---|
| optimize_mv_continuous | 1216 | 15.2 | 54.3 | 76.6 | 126.7 | classical (below) |
| optimize_discrete_fast | 710 | 8.4 | 25.0 | 35.4 | 285.8 | classical (below) |
| job_status | 471 | 2.4 | 7.9 | 11.7 | 15.7 | p99 < 50 |
| **classical /v2/optimize** | 1926 | **12.0** | | **70.9** | | p50 < 60, p99 < 250 |

## Alert drills (baseline silent -> fault fires -> recovery resolves)

| Alert | Baseline silent | Fires under fault | Resolves | Pass | Evidence |
|---|---|---|---|---|---|
| ServiceLatencyHigh | True | True | True | PASS | firing_minutes {'baseline': 0, 'fault': 5, 'recovery': 0}; fault {'latency_ms': 400}; optimize_p99_ms_baseline_max 134.99999999999994; optimize_p99_ms_fault_median 497.5 |
| ServiceErrorRateHigh | True | True | True | PASS | firing_minutes {'baseline': 0, 'fault': 9, 'recovery': 0}; fault {'error_rate': 0.1}; error_rate_baseline_max 0.0; error_rate_fault_median 0.0967741935483871 |
| SolverFallbackHigh | True | True | True | PASS | firing_minutes {'baseline': 0, 'fault': 15, 'recovery': 1}; fault {'fail_solvers': ['clarabel_qp', 'cvx_clarabel', 'cvx_osqp', 'cvx_scs']}; fallback_rate_baseline_max 0.0; fallback_rate_fault_median 0.5 |
| BudgetHigh | True | True | True | PASS | firing_minutes {'baseline': 0, 'fault': 2, 'recovery': 0}; spend_at_fault_end 0.9; guard_blocks_over_allowance True |
| DataDrift | True | True | True | PASS | firing_minutes {'baseline': 0, 'fault': 4, 'recovery': 0}; baseline_max_features_over 0; fault_features_over 4; replay_features_over [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] |
| PredictionDrift | True | True | True | PASS | firing_minutes {'baseline': 0, 'fault': 3, 'recovery': 0}; baseline_ic_21d [0.179, 0.1648, 0.1643, 0.1577, 0.1539, 0.1906]; fault_ic_21d [-0.179, -0.1648, -0.1643, -0.1577] |
| PerformanceDrift | True | True | True | PASS | firing_minutes {'baseline': 0, 'fault': 6, 'recovery': 0}; floor -1.5489808458361196; fault_min_sharpe -6.244204955379275; paper_replay_sharpe_63d_min -2.8539626810951177; paper_replay_days_below_floor 10 |

| CanaryRollback (promotion workflow) | - | - | - | PASS | promote: final champion, champion inverse_vol@v1; rollback: final rolled_back, champion equal_weight@v1; audit chains valid |

## Champion / challenger gate (research window before the replay)

| Challenger | Sharpe | Champion (1/N) Sharpe | Uplift | DSR | Paired p (raw) | Paired p (Holm) | Result |
|---|---|---|---|---|---|---|---|
| A: min_var | 1.19 | 0.85 | +38.8% | 1.000 | 0.028 | 0.140 | archived: paired p (Holm) 0.140 >= 0.05 |
| A: inverse_vol | 0.92 | 0.85 | +7.9% | 0.996 | 0.054 | 0.140 | archived: paired p (Holm) 0.140 >= 0.05 |
| A: risk_parity | 0.96 | 0.85 | +12.2% | 0.997 | 0.031 | 0.140 | archived: paired p (Holm) 0.140 >= 0.05 |
| A: hrp | 1.03 | 0.85 | +19.9% | 0.999 | 0.033 | 0.140 | archived: paired p (Holm) 0.140 >= 0.05 |
| A: mean_variance | 1.07 | 0.85 | +25.4% | 0.999 | 0.112 | 0.140 | archived: paired p (Holm) 0.140 >= 0.05 |
| B: min_var | 0.82 | 1.01 | -18.7% | 0.992 | 0.858 | 1.000 | archived: Sharpe uplift -18.7% < 5%; paired p (Holm) 1.000 >= 0.05 |
| B: inverse_vol | 0.96 | 1.01 | -5.3% | 0.998 | 0.908 | 1.000 | archived: Sharpe uplift -5.3% < 5%; paired p (Holm) 1.000 >= 0.05 |
| B: risk_parity | 0.99 | 1.01 | -1.6% | 0.999 | 0.634 | 1.000 | archived: Sharpe uplift -1.6% < 5%; paired p (Holm) 1.000 >= 0.05 |
| B: hrp | 0.93 | 1.01 | -7.4% | 0.997 | 0.818 | 1.000 | archived: Sharpe uplift -7.4% < 5%; paired p (Holm) 1.000 >= 0.05 |
| B: mean_variance | 0.72 | 1.01 | -28.6% | 0.979 | 0.966 | 1.000 | archived: Sharpe uplift -28.6% < 5%; paired p (Holm) 1.000 >= 0.05 |

## Paper-trading replay

**A** (simulated, 2024-12-02 -> 2025-11-28, 4 accounts, rebalance every 21 sessions): champion `equal_weight@v1`; paper return 8.12% vs backtest engine 9.86% (daily correlation 0.995, tracking error 1.38% p.a.); paper Sharpe 0.63; 1508 fills, costs 0.6868% of capital; alerts observed at rebalances: DataDrift, PerformanceDrift, PredictionDrift.

**B** (simulated, 2024-12-02 -> 2025-11-28, 4 accounts, rebalance every 21 sessions): champion `equal_weight@v1`; paper return 18.98% vs backtest engine 18.61% (daily correlation 0.999, tracking error 1.00% p.a.); paper Sharpe 0.95; 1508 fills, costs 0.7918% of capital; alerts observed at rebalances: DataDrift, PerformanceDrift, PredictionDrift.

## RQ5 - can the platform run continuously with monitored drift and safe automated promotion?

* Continuous running: the paper trader ran 8 accounts through 2 universes day by day with the live code path; paper and backtest engines agree (daily correlation 0.995 or higher).
* Monitored drift: data, prediction and performance drift were evaluated at every rebalance; observed in the replay: A: DataDrift, A: PerformanceDrift, A: PredictionDrift, B: DataDrift, B: PerformanceDrift, B: PredictionDrift; every alert fired under its fault in the drills and resolved after it.
* Safe automated promotion: 10 of 10 challengers archived by the statistical gate (passed: none); in the replay, promoted to champion: none, rolled back: none. The drill promoted a forced challenger only after 2 shadow and 2 canary cycles and rolled another back automatically on an alert during its canary; all audit chains verify.
* Answer: **yes, within this scope** - a staging stack on one machine with simulated brokers; live Alpaca paper trading and the forward run after the holdout window are the remaining evidence (Phase 7).

## Reading this report

* Drills are time-compressed: one evaluation stands for one minute (service alerts) or one rebalance / week (drift alerts); `for` durations are honoured in evaluations.
* The paper replay runs the live code path on the 12 months before the locked holdout (2025-12-01); forward paper trading starts after the holdout window.
* Load-test latencies are end to end (client to client) on the machine that ran this report.
