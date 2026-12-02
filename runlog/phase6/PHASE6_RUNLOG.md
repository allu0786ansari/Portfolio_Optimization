# Phase 6 runlog — Production stack (proposal Weeks 17–18)

| | |
|---|---|
| Branch | `phase6` (from `main` @ `7f4634d`, after the Phase 5 merge) |
| Dates | 2026-12-02 |
| Exit gate (proposal §12) | *Load test meets SLOs; alert drills pass* |
| Result | **PASS on real data**. Classical `/v2/optimize` p50 12 ms and p99 71 ms (SLOs 60 / 250 ms); job status p99 12 ms (SLO 50 ms); 0 errors at 40 req/s; 8 / 8 alert drills pass. Workflow run [46907498573](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46907498573); [report](artifacts/real/report.md) |
| How to run | [`PHASE6_HOW_TO_RUN.md`](PHASE6_HOW_TO_RUN.md) |
| Merged | 2026-12-02, after the user's local Windows run (`phase6-smoke`: exit gate PASS) |

## 0. Operations contract

`config/operations.json` fixes:

- the SLOs (proposal §18.3);
- the alert thresholds (§13.2);
- the promotion gate and the shadow / canary rules (§13.3);
- the paper-trading set-up: replay over the 12 months before the locked holdout, 4 accounts per universe,
  monthly rebalancing, a 25 % canary.

**v2 of the contract was written after the first real-data run, which found two safety bugs (§3.1).** The changes
are recorded in the file itself.

## 1. What was built

| Area | Module | What it does |
|---|---|---|
| API v2 | `pfo/api/app.py`, `core.py` | `POST /v2/optimize` returns 200 synchronously for classical / fast / ≤ 10 s requests, otherwise 202 + a job id. Also `/v2/jobs/{id}`, `/v2/allocate` (as-of → data → registered strategy → certified weights), `/v2/solvers`, `/v2/leaderboard`, `/v2/registry`, `/v2/router/decisions`, `/v2/pipeline/{daily,retrain,benchmark}`, `/health`, `/ready`, `/metrics`. Idempotency keys on every POST. It never trains (ADR-03). |
| Jobs | `pfo/api/jobs.py` | Durable SQLite queue (WAL): atomic claims per pool (`cpu`, `quantum`), heartbeats, re-queue of jobs whose worker died. Workers are separate processes (`pfo-worker`); `PFO_EMBEDDED_WORKERS` gives a one-process dev set-up. Redis + Celery is the scale-out path. |
| Auth | `pfo/api/auth.py` | API keys stored as SHA-256 digests (`PFO_API_KEYS`), compared in constant time; fail closed (503) without keys; per-key token-bucket rate limit (429). `pfo-api-key` generates a key and its digest. |
| Metrics | `pfo/api/metrics.py` | Request counts and latency per route. Also exported: optimize latency (classical vs gate-model simulator), router requests / fallbacks / infeasible answers, solver runs and time, jobs by status, spend ratio, drift gauges, paper NAV, registry aliases. |
| Router (changes) | `pfo/router/*` | **Direct Clarabel QP adapter**: an MV solve takes ~3 ms instead of ~25 ms through cvxpy. **`mode = fast`** runs the safety net only (Phase 5: as good as any solver). Capabilities are cached (`cvxpy.installed_solvers()` cost 10 ms per call). Convex solvers get time limits. **HiGHS was removed**: its QP path looped without returning on MV + turnover (found by the drills). |
| Registry | `pfo/mlops/registry.py` | Models (strategy spec + evidence), aliases `champion` / `challenger` / `shadow` / `canary`, and an append-only **hash-chained audit trail** (`verify_audit` detects edits). A cross-process lock (several API workers; Windows sharing violations) and an atomic `ensure_champion`. Optional MLflow alias mirroring. |
| Promotion | `pfo/mlops/promotion.py` | Statistical gate: DSR ≥ 0.95; paired Sharpe-difference test by stationary bootstrap with Holm across the round, p < 0.05; ≥ 5 % uplift. Only the best passer goes to shadow. Shadow lasts 2 cycles, then canary (25 % of the accounts) for 2 cycles, then promotion. **Automatic rollback** on PerformanceDrift / ServiceErrorRateHigh / SolverFallbackHigh, and **no promotion while one fires**. |
| Paper trading | `pfo/paper/*` | Accounts follow registry aliases: champion, canary for the first quarter of accounts, and a logged shadow. Decide at the close of t, trade at the open of t+1 with the Phase 1 cost model, mark to market daily. The ledger (NAV, fills, decisions, events) goes to SQLite. The Alpaca paper broker is used only with `ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY`. |
| Monitoring | `pfo/monitoring/drift.py`, `alerts.py` | Data drift is PSI / KS of 6 key features (63-session window vs a 3-year reference). Prediction drift is the 21-day IC of the registered forecast (12-1 momentum), counted in weekly checks. Performance drift is the 63-day paper Sharpe vs the 5th percentile of the backtest. The alert engine has Prometheus semantics (`for`, resolve). |
| Alert rules as code | `mlops/monitoring/alerts.yml`, `tests/alerts/rules_test.yml` | 7 Prometheus rules, unit-tested with `promtool test rules` in CI and in the real-data workflow. A test checks that the thresholds equal the operations contract. |
| Drills | `pfo/monitoring/drills.py` | Every alert is checked in three steps: baseline silent → fault fires → recovery resolves. Service alerts run against the real API with fault injection (`PFO_ENABLE_FAULTS=1` only) and the real `/metrics`. Solver alerts use injected adapter failures and a paid adapter. Drift alerts use real data with an injected shift. The canary drill runs the full promotion workflow. |
| Load test | `pfo/loadtest.py` | Starts the API with N uvicorn workers + 1 embedded job worker. Open-loop Poisson arrivals at 40 req/s: MV N = 20/50/100, P1/P2 `mode=fast`, and job-status polls. |
| Pipelines | `pfo/pipeline.py`, `mlops/airflow/dags/pfo_pipelines.py` | `daily`: data → curate → forward paper trading (from 2026-12-01, after the holdout window) → drift monitors → snapshot exported by `/metrics`. `retrain`: challengers' backtests → gate → registry. `benchmark`: router evaluation refresh. Airflow DAGs only enqueue `/v2/pipeline/*` jobs (no ML code in Airflow) and work on Airflow 2.9 and 3. |
| Dashboard | `dashboard/pages/5–7` | Quantum Lab (leaderboard, gap vs size, TTS99, hypotheses), Router Decisions (evaluation, live decisions with predicted utilities), Operations (paper NAV, monitors, alert drills, registry + audit). |
| Deployment | `serving/Dockerfile`, `docker-compose.yml`, `mlops/monitoring/*` | One image for the API and the workers (CPU torch, SCIP, solvers, selector and instance library inside, no secrets). Compose runs `api`, `worker`, `quantum-worker`, Prometheus with the rules, Grafana with a provisioned dashboard, the dashboard, MLflow and Airflow. |
| Retired | `serving/main.py` etc. | The v1 API (`/predict`, `/retrain/*`), its tests and the v1 alert trigger. |

CI (every push) runs:

- the Phase 6 smoke on Linux and Windows;
- an API v2 container smoke test: health, fail-closed auth, a sync solve by `problem_ref`, `/metrics`, and no
  `.env` in the image;
- a load test against the container (4 uvicorn workers);
- `promtool check rules` and `test rules`;
- a Trivy vulnerability scan (report only) and an SPDX SBOM (artifact).

## 2. Results (real data, run 46907498573)

Environment: GitHub Actions, Ubuntu, 4 vCPU, 15 GB. Fresh download, then curated A (India) and B (US). Tests:
leakage 35 passed, Phase 6 23 passed, promtool SUCCESS.

**Load test** (4 uvicorn workers, open-loop 40 req/s for 60 s):

| Request | n | p50 ms | p99 ms | SLO |
|---|---|---|---|---|
| MV continuous (N = 20–100) | 1216 | 15.2 | 76.6 | |
| P1 / P2 `mode=fast` | 710 | 8.4 | 35.4 | |
| **classical `/v2/optimize`** | 1926 | **12.0** | **70.9** | p50 < 60, p99 < 250 ✔ |
| job status | 471 | 2.4 | 11.7 | p99 < 50 ✔ |

0 errors; throughput equals the offered load.

**Alert drills:** 8 / 8 pass.

| Alert | Fault | Evidence |
|---|---|---|
| ServiceLatencyHigh | +400 ms per optimize | p99 baseline ≤ 135 ms → 498 ms; fires after its 10 min `for`, resolves |
| ServiceErrorRateHigh | 10 % injected 503s | 9.7 % errors; fires after 5 min, resolves |
| SolverFallbackHigh | all convex adapters fail | 50 % fallback; the breakers open; recovers after the cool-down |
| BudgetHigh | paid adapter spends 90 % | fires above 80 %; the guard blocks spending past 100 % |
| DataDrift | feed scale error (vol, spreads, dispersion × 2.5–4, traded value / 10) | 4 features with PSI > 0.25; baseline windows from the reference period: 0 |
| PredictionDrift | forecast sign bug | IC +0.16 → −0.16; fires after 2 weekly checks |
| PerformanceDrift | 20-session drawdown | 63-day Sharpe −6.2 vs floor −1.55 |
| CanaryRollback | alert during the canary | rolled back, 1/N stays champion; the other scenario promotes after 2 shadow + 2 canary cycles; audit chains valid |

**Champion / challenger gate.** The gate runs on the research window before the replay, with 5 challengers per
universe. All 10 were archived.

- In India, min-var, risk parity and HRP have raw paired p 0.028–0.033 with DSR ≥ 0.997 and uplifts of 12–39 %.
  After Holm across the round, p is 0.14, so they fail.
- In the US, every challenger has a lower Sharpe than 1/N.
- This agrees with Phase 3: no gain over 1/N survives multiple-testing control.

**Paper-trading replay** (2024-12-02 → 2025-11-28, the live code path day by day):

| | A (India, ₹1 cr per account) | B (US, $100k per account) |
|---|---|---|
| Champion | 1/N | 1/N |
| Paper return vs backtest engine | 8.12 % vs 9.86 % (corr 0.995, TE 1.4 % p.a.) | 18.98 % vs 18.61 % (corr 0.999, TE 1.0 % p.a.) |
| Paper Sharpe | 0.63 | 0.95 |
| Fills; costs | 1508; 0.69 % of capital | 1508; 0.79 % of capital |
| Alerts at rebalances | PerformanceDrift (Feb 2025); PredictionDrift (6 of 12); DataDrift (5 of 12, H2 2025) | PerformanceDrift + PredictionDrift (Apr 2025); DataDrift (3 of 12) |

**Daily pipeline** on the fresh data (`artifacts/real/monitor_snapshot.json`):

- forward paper trading started on 2026-12-01: 2 sessions, NAV 0.991 (A) and 0.999 (B);
- DataDrift fires in A (spread PSI 1.29);
- PredictionDrift fires (momentum IC negative for 7 and 5 weekly checks).

## 3. What it means (RQ5)

**Can the platform run continuously with monitored drift and safe automated promotion?** Yes, within the scope
here: one staging host, simulated brokers, and a time-compressed replay.

* **Continuous running.** The paper trader ran 8 accounts for a year with the same code path the daily pipeline
  uses. Paper and backtest engines agree (daily correlation ≥ 0.995). The small return gap in India comes from
  execution details: share rounding, open-price fills and the cash buffer. Forward paper trading has started
  after the holdout window.
* **Monitored drift.** All monitors ran at every rebalance and every alert passed its drill. The replay shows real
  events firing PerformanceDrift: India's correction in February 2025 and the US tariff shock in April 2025.
* **Safe automated promotion.** The workflow is: gate → shadow → canary → promotion, with rollback and an
  audit trail. It works in the drill, and on real data it correctly promoted nothing.

### 3.1 Bugs the real-data run found (fixed, contract v2)

The first real-data run (46902395559) passed the exit gate but exposed two safety bugs in the promotion workflow.
Each produced a wrong outcome in that run:

1. **Rollback never triggered on real alerts.** The contract listed `performance_drift`, but the alert engine
   emits `PerformanceDrift`. In India a canary (HRP) was promoted to champion on 2025-02-28 *while PerformanceDrift
   was firing*. The drill had injected the same misspelled name, so it passed. Fix:
   - the contract uses the engine's names;
   - a test checks that the names match;
   - promotion is blocked while a blocking alert fires;
   - the drill injects the real name.
2. **Several challengers shadowed at once.** Three challengers passed the gate in India, and each overwrote the
   `shadow` alias. Fix: only the best passer goes to shadow, and the paired test is Holm-adjusted within the round.
   This is a stricter gate than v1. It is a post-hoc change, recorded in the contract with its reason, and it makes
   the system promote less, never more.

Other fixes found by the drills and CI:

- the HiGHS QP hang;
- the router's thread pool blocking process exit;
- the PSI baseline design (see §4);
- Windows: one uvicorn process (no socket sharing) and the registry lock;
- the service drills now warm up first. On a machine whose fault-free p99 is already near the SLO, the latency
  drill raises its threshold above that machine's own baseline, so that it tests the alert path; SLO compliance is
  the load test's job. Example: the Windows CI runner has a baseline p99 of 220 ms, so the drill uses a 440 ms
  threshold with a 659 ms fault, and passes.

## 4. Open items

* **Alert fatigue.** With the proposal's thresholds, DataDrift and PredictionDrift fire at 3–6 of 12 monthly
  checks on real data. Market regimes move raw feature distributions, and 12-1 momentum had a weak 2025. Both are
  tickets, not pages. Phase 7 should recalibrate on the full history: a PSI threshold per feature, and an IC alert
  on the forecasts a challenger actually uses.
* **Not exercised here:**
  - live Alpaca paper trading (no credentials);
  - hardware QPU jobs;
  - Airflow running the DAGs (they are tested for syntax and contract only);
  - Grafana / Alertmanager routing to Slack or e-mail;
  - Terraform / Helm / EKS (no cloud account). The staging environment is the container on the CI runner.
* **Load test:**
  - the SLOs are met at 40 req/s on 4 vCPU in the workflow (p99 71 ms) and against the API container in CI
    (p50 19 ms, p99 86 ms, 4 uvicorn workers);
  - on the Windows CI runner, one uvicorn process gives p99 ≈ 260 ms, so on Windows the load test is reported but
    not gated (the report says so);
  - a capacity test (the saturation point) is Phase 7 work.
* **Image scan:** Trivy reports 7 HIGH (0 CRITICAL) fixable OS / library vulnerabilities in the API image. This is
  report-only for now; base-image and dependency bumps are Phase 7 hardening.
