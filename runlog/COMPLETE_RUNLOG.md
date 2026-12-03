# Complete run log — Portfolio Optimization Engine v2 (Phases 0–7)

One page per phase is in `runlog/phaseN/PHASEN_RUNLOG.md`; this file is the consolidated record: what was
built, what each exit gate showed on real data, what went wrong and was fixed, and what the project concludes.
Every number here comes from a committed artifact in `runlog/phaseN/artifacts/real/` (the README's results
blocks are generated from the same files by `pfo-readme`). The cross-phase analysis is in
[`docs/RESULTS.md`](../docs/RESULTS.md).

## Timeline

| Phase | Weeks (proposal) | Built on | Exit gate | Real-data evidence | Merged |
|---|---|---|---|---|---|
| 0 Remediate | 1–2 | 2026-11-25 | leakage suite passes on v1 data; CI < 10 min | run 45670281110 | 2026-12-01 |
| 1 Data & backtester | 3–5 | 2026-12-01 | 1/N and min-var reproduce reference statistics | run 46645898021 | 2026-12-01 |
| 2 Signals & risk | 6–8 | 2026-12-01 | ≥ 1 forecaster passes the rank-IC rule | run 46668726479 | 2026-12-02 |
| 3 Classical & RL | 9–10 | 2026-12-02 | strategy CPCV report with DSR/PBO | run 46730335080 | 2026-12-02 |
| 4 Quantum | 11–14 | 2026-12-02 | pre-registered benchmark executed | runs 46806168322, 46841127702 | 2026-12-02 |
| 5 Router | 15–16 | 2026-12-02 | router regret target met | run 46881448126 | 2026-12-02 |
| 6 Production | 17–18 | 2026-12-02 | load test meets SLOs; alert drills pass | run 46907498573 | 2026-12-02 |
| 7 Validate & publish | 19–20 | 2026-12-02/03 | acceptance criteria signed off | run 46950750218 (holdout opened once) | 2026-12-03, tag `v2.0.0` |

Every phase: built on its own branch from `main`; CI on Ubuntu and Windows on every push; real data downloaded
fresh on GitHub Actions (Yahoo Finance is not reachable from the build sandbox) with outputs committed back;
then run locally by the project owner on Windows 11 / VS Code before the merge.

## Phase 0 — Remediation

**Built:** the leakage-safe core (`pfo.timing` contract: decide at close *t* with rows ≤ *t*, execute at
*t + lag*), non-overlapping walk-forward folds, an exact daily simulator, a 12-check leakage scanner with an oracle
canary and a positive control; fixes for the v1 defects (look-ahead in the RL reward, overlapping test windows,
public default API key, training inside the API process).

**Real data:** 12/12 leakage checks pass on both markets. The corrected v1 baseline (27 non-overlapping folds,
3,401 unique out-of-sample days, PPO retrained per fold) gives RL Sharpe 1.07 (Nifty) and 1.19 (S&P) against
1.15 and 1.42 for equal weight — ΔSharpe −0.08 (p = 0.58) and −0.23 (p = 0.14). **The v1 headline (Sharpe 1.47,
p = 4×10⁻²², 29/30 windows won) does not survive the fixes.**

## Phase 1 — Data platform and backtester

**Built:** point-in-time universes A (India), B (US) and C (global, USD) from candidate pools including former
members; exchange calendars, FX, corporate-action repair and quarantine, quality cards; a versioned feature
registry; a share-based event-driven backtester executing on each asset's own exchange at the next open with
commission, half-spread and square-root impact; CPCV, PBO, DSR, Hansen SPA.

**Real data:** the event engine, a vectorised reference and the Phase 0 simulator agree to 6.7×10⁻¹⁶. No classical
configuration beats 1/N (SPA p = 0.53–0.69). Survivorship bias is large: holding today's most liquid names adds
6.5–7.1 %/yr CAGR to equal weight (the Phase 0 S&P Sharpe of 1.42 becomes 0.88 point-in-time).

## Phase 2 — Signals and risk

**Built:** walk-forward rules, Ridge, LightGBM, PatchTST and Chronos-Bolt forecasters on rank-Gauss features;
CPCV rank-IC admission rule; conformal intervals; regimes; shrinkage covariance, co-skewness and co-kurtosis.

**Real data:** 17 of 42 forecaster tests admitted, 3 after Holm (A 5-day LightGBM, A 5-day reversal, C 21-day
LightGBM). Best rank ICs 0.03–0.05 — real but small signal. Conformal coverage on target; shrinkage beats the
sample covariance everywhere; co-skewness is noise at a one-year window.

## Phase 3 — Classical optimisers and RL (RQ1, RQ2)

**Built:** the holdout lock (`config/holdout.json`, 2025-12-01 →, SHA-checked); walk-forward signal book; ten
convex/MIQP strategies (min-var, risk parity, HRP, MVO ×2, robust MVO, CVaR, Black-Litterman, MIQP via SCIP);
a redesigned RL allocator and meta-allocator (PPO, walk-forward folds, seed ensembles).

**Real data (2016-01 → 2025-11):** no strategy beats 1/N (SPA p = 0.66–0.83; best signal-fed vs 1/N monthly
p = 0.33–0.90); RL does not beat MVO on the same signals (p = 0.05–0.24) and its returns correlate 0.989–0.998 with
1/N. Risk-based allocations lower volatility and drawdown at similar Sharpe.

## Phase 4 — Quantum benchmark (RQ3)

**Built:** a solver-independent IR for P1–P4 compiled to QUBO/HUBO and SCIP; SA, tabu, simulated bifurcation,
native polynomial SA; QAOA, XY-QAOA, CVaR-VQA and BF-DCQO on simulators; D-Wave/IBM adapters (not run, no
credentials); a pre-registration (`24e3e187…`); sharded GitHub workflow with a per-instance cache.

**Real instances:** 36 instances × 30 seeds; 184 cells, 0 missing. H1 supported (no solver beats SA on P1/P2),
H2 rejected as stated (native HUBO far better on P3, slightly worse on P4), H3 supported (post-processing closes
every gap, including random sampling's), H4 supported (XY mixer feasible 1.00 vs 0.40). **No quantum advantage at
these sizes**; P3 circuits are far from hardware-ready (depth 25,471 at 16 qubits). Draft paper:
[`docs/BENCHMARK_REPORT.md`](../docs/BENCHMARK_REPORT.md).

## Phase 5 — Solver router (RQ4)

**Built:** `PortfolioProblem` API schema, certificates, adapters, a quantile-GBM selector, policies (learned,
race, pinned, single best, cheapest, fast), a classical safety net, circuit breaker and budget guard; a
pre-registration (`beb7c9ee…`) with a date split (train 2011–2018, held out 2019–2025).

**Real instances:** 120 held out — median regret 0.000 %, 100 % within 1 %, 0 infeasible, 0.45 CPU-s vs 9.34 s
racing all. The safety net alone (~0.01 s) also has zero median regret: the router's value is cost control,
provenance and robustness, not quality. **Fix found by the owner's local run:** `ZeroDivisionError` in
`Selector.fit` on small quick runs (constant-quantile fallback below 8 rows).

## Phase 6 — Production (RQ5)

**Built:** API v2 (FastAPI, hashed API keys, token-bucket rate limit, Prometheus metrics); SQLite job queue with
idempotency; file registry with hash-chained audit; statistical promotion (DSR, Holm, uplift; shadow → canary →
promote; rollback); paper trader (simulated / Alpaca paper); drift monitors (PSI, IC, Sharpe floor); alert rules
tested with promtool and drilled; open-loop load test; Airflow DAGs; Docker stack; dashboard pages for the quantum
lab, router decisions and operations.

**Real data:** classical p50 12 ms / p99 71 ms (SLO 60 / 250), job status p99 12 ms (SLO 50), 0 errors at 40 rps;
8/8 drills; 10/10 challengers archived by the gate; paper vs backtest daily correlation 0.995 (A) and 0.999 (B).
**Two safety bugs found by the real run and fixed** (contract v2): alert-name mismatch that let a canary be
promoted during PerformanceDrift, and several challengers overwriting one shadow alias.

## Phase 7 — One-time holdout validation and release

**Built:** a pre-registration committed before any Phase 7 code (`610cb070…`); `pfo-phase7` with an unlock guard
(first unlock needs `--unlock`; same pre-registration → labelled reproduction; different → refused) and an unlock
record written before any holdout row is read; six predictions V1–V6; a system-scale leakage test; `pfo-readme`
(README results generated from artifacts, checked in CI); system design, model card, benchmark paper draft,
ADR-01…10, review checklist, acceptance matrix, demo script.

**Real data (holdout 2025-12-01 → 2026-11-30, opened once on 2026-12-02 19:29 UTC):** gate PASS; V6 holds (decisions
before the holdout identical with and without holdout data, max difference 0); 5 of 6 predictions hold:

* V1 — nothing beats 1/N: SPA p 0.924 (A), 0.122 (B), 0.764 (C). 1/N holdout Sharpe 0.28 / 0.69 / 0.60; in the US
  min-variance (1.36) and HRP (1.32) lead on point Sharpe, not significantly.
* V2 — **misses in one cell**: India's research-best min-variance fell to −0.25 (band floor −0.20); 1/N inside
  everywhere.
* V3 — RL ≈ 1/N (correlation 0.992–0.995). V4 — router targets met on 60 holdout instances. V5 — paper tracks the
  engine (correlation 1.000 / 0.993; US paper +13.8 % vs engine +10.9 %, likely rebalance-grid timing).
* Drift monitors fired DataDrift at 8/12 rebalances in India with no performance consequence: thresholds need
  recalibration on forward data.

## What went wrong along the way (and how it was caught)

| Phase | Problem | Caught by | Fix |
|---|---|---|---|
| 0 | v1 RL reward used a return the agent could already see; overlapping test windows | audit + leakage scanner | timing contract, non-overlapping folds; v1 retracted |
| 1 | survivorship bias in the fixed v1 tickers (+6.5–7.1 %/yr) | PIT pools vs static comparison | point-in-time eligibility |
| 4 | SCIP and energy evaluation running out of memory on the runners | real-data workflow | per-worker SCIP memory limit; chunked energies |
| 4 | per-instance cache digests differing across CPUs | sharded workflow | cache matched by instance name; curated data reused via `reuse_run_id` |
| 5 | `ZeroDivisionError` in `Selector.fit` on small runs | owner's local run | constant-quantile fallback; regression test |
| 6 | rollback never triggered (alert-name mismatch); multiple shadows | real-data run | contract v2, name test, blocking alerts, Holm within round |
| 6 | HiGHS QP hang blocking process exit | CI | HiGHS removed, time limits |
| 6 | Windows: uvicorn multi-worker sockets, registry file locking | Windows CI / owner's run | one process on Windows; cross-process file lock |
| 7 | dispatch-only workflow not registered from a non-default branch | GitHub API | unlock triggered by an auditable request commit |
| 7 | README generator paraphrased two hypotheses loosely | review before release | pre-registered wording; README regenerated |

## Conclusions

1. **v1's result was an artefact.** With look-ahead removed and windows made non-overlapping, the RL agent is
   indistinguishable from equal weight (Phase 0).
2. **Equal weight is the benchmark to beat, and nothing here beats it** — not ten convex/MIQP optimisers, not RL,
   not signal-fed variants — on a ten-year research window or on a locked holdout opened once (RQ1, RQ2). Risk-based
   methods trade return for lower volatility and drawdown.
3. **Quantum and quantum-inspired solvers bring no advantage at the sizes that fit** (RQ3); their useful ideas —
   native higher-order encodings and constraint-preserving mixers — transfer to classical heuristics.
4. **A router with a classical safety net serves certified, feasible answers at a fraction of race-all cost**
   (RQ4), and the safety net alone is as good on these problems — an honest negative for learned selection.
5. **The platform runs as a monitored service** (RQ5): SLOs met with margin, alerts drilled, promotion gated
   statistically (it correctly promoted nothing), paper trading tracks the engine in both windows.
6. **Process is the product.** Timing contract, leakage suites, pre-registration, a SHA-locked holdout used once
   and README numbers generated from artifacts are what make these (mostly negative) results credible.
