# System design — Portfolio Optimization Engine v2

This document describes the system as built (v2.0.0). The proposal it implements is
`Document/portfolio_optimization_proposal_v2.docx`; decisions are recorded in [`docs/adr`](adr/README.md);
evidence for every number is in `runlog/phaseN/artifacts/real/`.

## 1. Purpose and scope

Build portfolios for three equity universes — **A** India (NSE, INR), **B** US (NYSE/Nasdaq, USD),
**C** global (A ∪ B in USD) — from point-in-time data, compare classical, reinforcement-learning and
quantum-inspired allocators honestly, serve the best available solver behind one API, and run the result
as a monitored paper-trading service. Not in scope: live trading with real money, intraday data.

## 2. Architecture

```
                        ┌───────────────────────── research (batch) ─────────────────────────┐
 Yahoo Finance ─► pfo-download ─► data/raw (+_manifest.json, SHA-256 per file)
                         │
                         ▼
                  pfo-curate ─► data/curated/{nifty,sp500,global}   quality card, eligibility masks,
                         │      FX to base currency, survivorship-aware membership, holdout lock
                         ▼
                  pfo-features ─► data/features (point-in-time panels)
                         │
           ┌─────────────┴───────────────┐
           ▼                             ▼
  signals (walk-forward ridge,     risk (shrinkage covariance,
  LightGBM, Chronos; conformal)    co-moments, regimes, scenarios)
           └─────────────┬───────────────┘
                         ▼
   allocators: 1/N · min-var · risk parity · HRP · MVO · robust MVO · CVaR · Black-Litterman ·
               MIQP (SCIP) · PPO allocator · PPO meta-allocator
                         │ target schedules
                         ▼
   event-driven backtester (next-open fills, commission + spread + square-root impact)
                         │ net returns
                         ▼
   statistics: bootstrap Sharpe CI · Newey-West paired tests · SPA · DSR · PBO · CPCV
                        └────────────────────────────────────────────────────────────────────┘

                        ┌──────────────────────── serving (online) ──────────────────────────┐
 client ─► API v2 (FastAPI, API keys, token bucket) ─┬─► sync path: classical / fast mode
                                                     └─► SQLite job queue ─► workers (cpu, quantum)
                                                                   │
                         Solver Router: problem IR ─► selector (quantile GBMs) ─► adapters
                         (SCIP, Clarabel, SA, Tabu, SB, QAOA-family simulators, hardware if credentials)
                         + classical safety net + certificates + circuit breaker + budget guard
                                                                   │
                         model registry (aliases, hash-chained audit) ◄─ promotion gate (DSR, Holm)
                         paper trader (simulated / Alpaca paper) ─► drift monitors ─► alert engine
                         Prometheus ─► Grafana · Streamlit dashboard · Airflow / pfo-pipeline
                        └────────────────────────────────────────────────────────────────────┘
```

## 3. Components

| Component | Code | Responsibility | Key interfaces |
|---|---|---|---|
| Downloader | `pfo.data.download` | raw OHLCV, benchmarks, FX, macro; manifest with SHA-256 | `pfo-download` |
| Curation | `pfo.data.curate` | calendars, repairs/quarantine, adjusted prices, eligibility, FX, quality card | `CuratedData`, `pfo-curate` |
| Holdout lock | `pfo.holdout` | SHA-checked holdout; `research_end`, `assert_outside_holdout` | env `PFO_UNLOCK_HOLDOUT` (Phase 7 only) |
| Features | `pfo.features` | point-in-time feature panels | `pfo-features` |
| Signals | `pfo.signals` | walk-forward forecasters retrained each January; conformal widths; admission tests | `SignalBook.at_row` |
| Risk | `pfo.risk` | covariance estimators, co-skewness/kurtosis, regimes | — |
| Strategies | `pfo.strategies`, `pfo.optimizers` | weights from returns and signals, convex and MIQP | `Strategy.weights(ctx)` |
| RL | `pfo.rl` | PPO allocator and meta-allocator, walk-forward folds | `run_walk_forward` |
| Backtester | `pfo.backtest` | event engine, costs, metrics, statistics | `run_events`, `metrics`, `stats` |
| Quantum | `pfo.quantum` | IR → QUBO/HUBO, exact SCIP, heuristics, circuit simulators, hardware adapters | `PortfolioIR` |
| Router | `pfo.router` | API problem schema, features, selector, policies, safety net, certificates | `Router.solve(problem)` |
| API | `pfo.api` | REST v2, auth, rate limit, jobs, metrics | `pfo-api`, `pfo-worker` |
| MLOps | `pfo.mlops` | registry, promotion gate, model specs | `Registry`, `Promoter` |
| Paper trading | `pfo.paper` | broker abstraction, accounts, ledger | `PaperTrader` |
| Monitoring | `pfo.monitoring` | data/prediction/performance drift, alert rules, drills | `AlertEngine` |
| Pipelines | `pfo.pipeline`, `mlops/airflow` | daily/weekly/monthly jobs outside the API | `pfo-pipeline` |
| Reports | `pfo.reports.phaseN`, `pfo.reports.readme` | phase reports, README generation | `pfo-phaseN`, `pfo-readme` |

## 4. Data and leakage control

* **Timing contract.** A decision at the close of day *t* uses rows ≤ *t* and executes at the next open of each asset's own exchange;
  labels are forward returns from *t+1*. The v1 bug (reward computed from a return already visible) is
  covered by a regression test.
* **Walk-forward everything.** Signals retrain each January on past data with purge/embargo; RL folds
  train on years before their test years; the router's selector trains on instances dated before its test
  instances.
* **Leakage suite.** `tests/leakage` (run in CI on Linux and Windows): future-row perturbation tests for
  features, signals, optimisers, instances, and — since Phase 7 — the whole pipeline (decisions before a cut
  are identical when later rows are appended).
* **Holdout.** ADR-09. Opened once in Phase 7.

## 5. Serving path and SLOs

`POST /v2/optimize` validates the problem, picks a pool (`cpu`/`quantum`) and answers synchronously when
the problem is convex, `mode` is `fast`, or the budget is under the sync limit; otherwise it returns `202`
with a job id (ADR-02). Workers claim jobs atomically; idempotency keys make retries safe.

SLOs (`config/operations.json`): classical optimise p50 ≤ 60 ms, p99 ≤ 250 ms; job status p99 ≤ 50 ms;
0 % errors in the load test (open-loop Poisson at 40 rps, 60 s); 99.5 % monthly availability. Phase 6
measured p50 12 ms, p99 71 ms, job status p99 12 ms, 0 errors (Linux runner).

## 6. Router

For each request: compute problem features → the selector predicts per-solver quantiles of gap and time →
policy (`learned`, `race`, `pinned`, `single_best`, `cheapest`, `fast`) chooses candidates under the SLA →
adapters run → certificates check feasibility and bound the gap → the safety net always runs (ADR-04) → the
best certified feasible answer is returned with its provenance. A circuit breaker isolates failing solvers;
a budget guard enforces cost limits; a small share of requests is logged for shadow (Thompson) evaluation.

## 7. Model lifecycle

Challengers are registered with evidence; the gate requires DSR ≥ 0.95, a Holm-corrected paired p < 0.05
across the round's challengers and ≥ 5 % Sharpe uplift; the best passer goes to shadow (2 cycles), then a
25 % canary (2 cycles), then champion. `PerformanceDrift`, `ServiceErrorRateHigh` or `SolverFallbackHigh`
blocks promotion and rolls back a canary. Every transition is in the hash-chained audit log (ADR-08).

## 8. Monitoring

Per rebalance: PSI of key features (63-session window vs a 3-year reference), 21-day rank IC of the
forecast, rolling 63-day paper Sharpe vs the 5th percentile of the backtest distribution. Service
metrics via Prometheus (`/metrics`); alert rules in `mlops/monitoring/alerts.yml` are unit-tested with
`promtool`; drills (`pfo.monitoring.drills`) inject each fault and check that its alert fires and resolves.

## 9. Deployment

`docker-compose.yml`: `api`, `worker` (cpu), `quantum-worker`, `dashboard`, `mlflow`, `prometheus`,
`grafana`, Airflow (`airflow-init`, `airflow-webserver`, `airflow-scheduler`). Images are pinned; CI builds the API
image, scans it with Trivy (report only) and writes an SPDX SBOM. Windows development runs one uvicorn process (multi-worker sockets are
not supported there).

## 10. Known limits

* Single-host queue and registry (ADR-07/08) — fine at the measured load, not horizontally scalable as is.
* Quantum results are from simulators; hardware adapters exist but were not run (no credentials).
* The holdout is one year; confidence intervals on one-year Sharpe ratios are wide.
* Yahoo Finance data: corporate-action and survivorship handling are best-effort and documented in the
  quality cards.
