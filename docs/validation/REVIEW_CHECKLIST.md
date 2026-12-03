# Independent review checklist — Phase 7 holdout validation

Referenced by `config/validation_prereg.json`. Items marked **auto** are checked by `pfo-phase7` and
reported in `runlog/phase7/artifacts/real/report.md` ("Independent review checklist"). Items marked
**manual** are signed in [`docs/ACCEPTANCE.md`](../ACCEPTANCE.md) by a reviewer who did not write the code
under review.

## A. Integrity of the holdout

| # | Item | How | Type |
|---|---|---|---|
| A1 | The holdout definition (`config/holdout.json`) is unchanged since it was locked in Phase 0 | SHA-256 equals `pfo.holdout.LOCK_SHA256` | auto |
| A2 | The validation was pre-registered before the unlock | `git log --follow config/validation_prereg.json` shows the commit before the unlock record's commit; the record names the pre-registration SHA | auto + manual |
| A3 | The holdout was opened once, or the run is a labelled reproduction | `UNLOCK_RECORD.json`; `pfo-phase7` refuses a different pre-registration | auto |
| A4 | No Phase 3-6 report read a holdout row (Phase 1 baselines and Phase 2 signal admission predate the lock and did include those dates - disclosed in `config/holdout.json`; they selected no Phase 3 parameter) | Phase 3-6 `summary.json` report research ends / instance dates before 2025-12-01; the leakage suites assert it | manual (read the four summaries) |
| A5 | Decisions before the holdout do not depend on holdout data (V6) | convex schedules with and without the holdout rows, max abs difference < 1e-9 | auto |

## B. The analysis is the pre-registered one

| # | Item | How | Type |
|---|---|---|---|
| B1 | Same pipeline as Phase 3 | `pfo.reports.phase3.simulate_universe`, same settings (recorded in `summary.json` -> `config.settings`) | auto |
| B2 | No strategy, signal, cost or hyper-parameter changed after Phase 3 | `git diff <phase3 merge>..<unlock commit> -- src/pfo/strategies src/pfo/signals src/pfo/backtest src/pfo/optimizers src/pfo/rl` is empty or behaviour-neutral | manual |
| B3 | Router selector unchanged since Phase 5 | `selector.version` in the report equals `runlog/phase5/artifacts/real/selector.json` | auto (reported) + manual |
| B4 | Every prediction V1-V6 evaluated and reported, failed ones included | "Predictions" table | auto |
| B5 | Deviations from the pre-registration are listed and justified | `runlog/phase7/PHASE7_RUNLOG.md` -> Deviations | manual |

## C. Numbers are sound

| # | Item | How | Type |
|---|---|---|---|
| C1 | Every holdout number comes from this run's artifacts | report generated from `summary.json`; README from artifacts (`pfo-readme --check` in CI) | auto |
| C2 | Costs included in every strategy return | event engine with commission, spread, square-root impact | auto |
| C3 | Multiple testing addressed | Hansen SPA vs 1/N; deflated Sharpe of the holdout-best with all strategies as trials | auto |
| C4 | Uncertainty shown | stationary-bootstrap 95 % CI for every Sharpe | auto (in tables) |
| C5 | Spot check: recompute one Sharpe and one paired test by hand from `holdout_returns.csv` | a few lines of pandas | manual |
| C6 | Data provenance | `data_manifest.json` with per-file SHA-256 committed next to the results | manual |

## D. Claims match evidence

| # | Item | How | Type |
|---|---|---|---|
| D1 | README, model card and benchmark report claim nothing the artifacts do not show | read against `summary.json` files | manual |
| D2 | Limitations stated (one-year holdout, simulators only for quantum, single-host production) | `docs/MODEL_CARD.md`, `docs/ACCEPTANCE.md` | manual |
