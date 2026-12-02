# Runbook - pfo v2 alerts

Every alert in `mlops/monitoring/alerts.yml` links here. Thresholds live in `config/operations.json`.
Drills for every alert run in `pfo-phase6` (Phase 6 report, section "Alert drills").

## ServiceLatencyHigh
*classical `/v2/optimize` p99 > 250 ms for 10 minutes (page).*

1. Grafana "pfo v2": is the latency on one path (`classical` vs `quantum_sim`) or on all routes? All routes → CPU
   saturation: check `pfo_jobs{status="running"}` and the worker containers (a worker on the API host steals CPU).
2. Look at the request mix: large MV problems (N > 300) or discrete problems without `mode=fast` are slower by design.
3. Mitigate: scale API replicas / uvicorn workers; move long requests to async (`wait=false`).
4. Close when p99 has been below the SLO for 10 minutes; note the cause in the incident log.

## ServiceErrorRateHigh
*more than 2 % of requests answer 5xx for 5 minutes (page).*

1. `docker logs portfolio-api` / pod logs: tracebacks, `OperationalError` from the job database (disk full, volume
   not mounted), `MemoryError`.
2. `GET /ready`: is the selector / registry / risk cache loaded? A missing artifact after a deploy gives 5xx on
   `/v2/allocate` only.
3. Roll back the image (CD keeps the previous `sha-` tag) if the errors started with a deploy.

## SolverFallbackHigh
*more than 5 % of router requests answered by the safety net over 30 minutes (ticket).*

1. `GET /v2/solvers`: which adapters have `breaker_open: true`? The breaker opens after 3 consecutive failures
   and retries after 5 minutes.
2. Solver-specific: SCIP memory (raise the container limit), a provider outage (D-Wave / IBM status page), a bad
   deploy of a solver library.
3. Answers stay certified and feasible (the safety net is a classical repair + local search), so this is a
   quality / cost ticket, not an outage.

## BudgetHigh
*QPU / cloud spend above 80 % of the monthly allowance (ticket).*

1. `pfo_spend_ratio` by provider. The budget guard rejects paid jobs that would exceed 100 %; nothing is spent beyond it.
2. Decide: raise the allowance (config) or let quantum jobs fall back to simulators / classical solvers until the
   next month.

## DataDrift
*PSI > 0.25 on at least 3 key features (63-day window vs the 3-year reference) (ticket).*

1. Read the daily snapshot (`artifacts/monitoring/latest.json`, `psi` per feature).
2. Distinguish a **feed problem** (one vendor field jumps: spreads x 10, traded value / 100, stale prices) from a
   **market regime** (volatility and dispersion up across the board, e.g. April 2025). Feed problem → re-download,
   check `pfo-curate` quality flags, block retraining until fixed. Regime → note it; the weekly retrain picks it up.
3. The Phase 6 replay shows the alert also fires on genuine regime changes; it is a ticket for that reason.

## PredictionDrift
*21-day IC of the registered forecast below 0 for 2 consecutive weeks (ticket).*

1. The champion (1/N) does not use the forecast; challengers that do are affected.
2. Check the forecast inputs (DataDrift), then trigger `pfo_on_alert_retrain`; do not promote any challenger that
   depends on the forecast while the alert is active.

## PerformanceDrift
*63-day Sharpe of the paper portfolio below the 5th percentile of the backtest (page).*

1. Is it the market (the benchmark fell as much) or the strategy (paper vs backtest engine diverge)? The Phase 6
   report's paper-vs-backtest check should stay at correlation ~1.
2. During a canary the promotion workflow rolls the canary back automatically and writes the audit record;
   verify with `GET /v2/registry`.
3. Never switch the champion by hand: use the registry (`set_alias` with a reason) so the audit chain stays valid.
