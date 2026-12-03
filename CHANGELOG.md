# Changelog

## Unreleased — results report

### Added

* `docs/RESULTS.md`: consolidated analysis of every experiment (Phases 0–7) with tables, tests and discussion.
* `pfo-figures` (`.\tasks.ps1 figures`): seven figures in `docs/figures/`, drawn only from committed artifacts and
  byte-reproducible; optional `docs` extra (matplotlib).
* README rewritten as a results-led project page; `pfo-readme` now also generates the key-findings block, a
  research-vs-holdout table and the research-question answers.

## v2.0.0 — 2026-12-03

The v2 rebuild described in `Document/portfolio_optimization_proposal_v2.docx`, delivered in eight phases
(`runlog/COMPLETE_RUNLOG.md`). Every number below comes from a committed artifact in `runlog/phaseN/artifacts/real/`.

### Retracted

* The v1 result (RL Sharpe 1.47, p = 4×10⁻²² vs 1/N) was produced by look-ahead in the reward and overlapping test
  windows. Corrected, the RL agent does not beat equal weight (Phase 0).

### Added

* **Phase 0:** timing contract, non-overlapping walk-forward, leakage scanner (12 checks), CI on Linux and Windows,
  security fixes (no default API key, no training in the API process).
* **Phase 1:** point-in-time universes A (India), B (US), C (global, USD); curation with quality cards; feature
  registry; event-driven backtester with market impact; CPCV, PBO, DSR, Hansen SPA.
* **Phase 2:** walk-forward forecasters (rules, Ridge, LightGBM, PatchTST, Chronos-Bolt) with an admission rule;
  conformal intervals; regimes; shrinkage covariance and co-moments.
* **Phase 3:** SHA-locked holdout; ten convex/MIQP strategies; redesigned RL allocator and meta-allocator.
* **Phase 4:** problem IR → QUBO/HUBO; SCIP baseline; SA, tabu, simulated bifurcation, polynomial SA; QAOA,
  XY-QAOA, CVaR-VQA, BF-DCQO simulators; hardware adapters; pre-registered benchmark.
* **Phase 5:** `PortfolioProblem` API schema, certificates, learned solver router with a classical safety net,
  circuit breaker and budget guard.
* **Phase 6:** API v2 (FastAPI, hashed API keys, rate limits, Prometheus), SQLite job queue, hash-chained model
  registry with statistical promotion, paper trading, drift monitors, alert rules with drills, load test, Airflow
  DAGs, Docker stack, dashboard pages.
* **Phase 7:** one-time pre-registered holdout validation (`pfo-phase7`), system-scale leakage test, README
  generated from artifacts (`pfo-readme`), system design, model card, benchmark report, ADR-01…10, acceptance
  matrix, demo script.

### Results

* RQ1/RQ2: nothing beats 1/N after costs and multiple-testing control — research window 2016–2025 and the locked
  holdout 2025-12 → 2026-11 (SPA p ≥ 0.12 everywhere); RL converges to near-1/N.
* RQ3: no quantum or quantum-inspired advantage at the sizes that fit; post-processing erases sampler differences.
* RQ4: the router meets its regret targets at ~5 % of race-all CPU; the safety net alone does as well.
* RQ5: SLOs met with margin (p99 71 ms vs 250 ms), 8/8 alert drills, paper trading tracks the engine.
* Holdout: V6 integrity holds; 5 of 6 pre-registered predictions hold (V2 misses for India's min-variance).

### Known gaps

See `docs/ACCEPTANCE.md`: QOBLIB submission, quantum hardware runs, cloud staging, demo video, DVC remote / feature
store; drift-alert thresholds to recalibrate on forward data; manual review sign-off.
