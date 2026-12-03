# Phase 7 runlog — One-time holdout validation and release (proposal Weeks 19–20)

| | |
|---|---|
| Branch | `phase7` (from `main` @ `099316c`, after the Phase 6 merge) |
| Dates | 2026-12-02 / 03 |
| Exit gate (proposal §12, §21) | *Acceptance criteria signed off*; for the validation itself (pre-registered): the holdout ran once against the pre-registration, V6 holds, and V1–V5 are evaluated and reported |
| Result | **Merged to `main` and tagged `v2.0.0` (2026-12-03)** after the owner's local PASS. **Validation gate PASS on real data**, opened once: workflow run [46950750218](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46950750218), [report](artifacts/real/report.md), [unlock record](artifacts/real/UNLOCK_RECORD.json). V6 holds (max weight difference 0); **5 of 6 predictions hold**; V2 misses for one strategy in India. Acceptance matrix: [`docs/ACCEPTANCE.md`](../../docs/ACCEPTANCE.md) |
| How to run | [`PHASE7_HOW_TO_RUN.md`](PHASE7_HOW_TO_RUN.md) |

## 0. Pre-registration and the unlock

`config/validation_prereg.json` (SHA-256 `610cb070d962216990acda23a53465ce517c40b49f38608eaa753575160c5b40`) was
committed in `9f01244`, **before any Phase 7 code existed**. It fixes the holdout (2025-12-01 → 2026-11-30), the
pipeline (Phase 3 `simulate_universe`, Phase 3 settings: RL 20,000 steps × 3 seeds, MIQP 20 s, 2,000 bootstrap
draws, seed 0), the six predictions V1–V6, the statistics and the gate.

The unlock was requested by an auditable commit (`fd00e37`, [`UNLOCK_REQUEST.md`](UNLOCK_REQUEST.md)), which
triggered the workflow `phase7-validation.yml`:

| Step | Result |
|---|---|
| 0. Pre-registration and holdout lock unchanged | SHA-256 checked |
| 1. Fresh download, curation, features (through 2026-12-02) | [download log](artifacts/real/download_log.txt), [manifest](artifacts/real/data_manifest.json) |
| 2. Leakage suites and tests, holdout still locked | 36 leakage tests passed (incl. the new system-scale test); 305 tests passed |
| 3. `pfo-phase7 --source curated --unlock` | unlock record written at 19:29:29 UTC before any holdout row was read; finished 19:52:36 UTC (23 min) |
| 4. Commit outputs + unlock record | `7b7cd40` |
| 5. Gate | PASS |

Ordering checks: `9f01244` (pre-registration) is an ancestor of `fd00e37` (unlock request); between the Phase 3
merge (`fecec2d`) and the unlock commit, the only change under `src/pfo/{strategies,signals,backtest,optimizers,rl}`
and `src/pfo/reports/phase3.py` is the `simulate_universe` refactor (no behaviour change; Phase 3 quick PASS before
and after).

## 1. What was built

| Item | Where |
|---|---|
| Holdout validation: unlock guard (`--unlock` required for the first unlock; a second run with the same pre-registration is labelled a reproduction, a different one is refused), unlock record written before any holdout row is read, scoped unlock context (`PFO_UNLOCK_HOLDOUT` set in-process only), V1–V6, router on holdout instances, paper replay, automated review checklist, gate | `src/pfo/reports/phase7.py` (`pfo-phase7`) |
| System-scale leakage test: the whole Phase 3 pipeline takes identical decisions before a cut whether or not it sees later rows | `tests/leakage/test_phase7_leakage.py` |
| README generator (ADR-06): results, status and provenance blocks from the committed `summary.json` files with SHA-256; CI fails if the README drifts | `src/pfo/reports/readme.py` (`pfo-readme`), `tests/unit/test_readme.py`, CI step |
| One-time validation workflow (commits the unlock record even if the run fails; never cancels an open run) | `.github/workflows/phase7-validation.yml` |
| README v2 (v1 retraction note, generated results), system design, model card, benchmark paper draft, ADR-01…10, review checklist, acceptance matrix, demo script | `README.md`, `docs/` |
| Tasks: `phase7-smoke`, `phase7-report`, `readme`, `readme-check` (PowerShell, Makefile, VS Code); CI smoke on Linux and Windows | `tasks.ps1`, `Makefile`, `.vscode/tasks.json`, `ci.yml` |

## 2. Results (real data, run 46950750218)

### 2.1 Predictions

| | Prediction | Result |
|---|---|---|
| V1 | no strategy beats 1/N (SPA p ≥ 0.05 in every universe) | **holds** — SPA p A 0.924, B 0.122, C 0.764 |
| V2 | holdout Sharpe of 1/N and of the research-best strategy inside the 5–95 % band of rolling one-year research Sharpes | **does not hold** — India's min-variance: −0.25 vs a floor of −0.20; 1/N is inside in all three universes |
| V3 | RL allocator vs 1/N daily correlation ≥ 0.95 | **holds** — 0.995, 0.992, 0.993 |
| V4 | learned router meets the Phase 5 targets on holdout instances | **holds** — 60 instances (75 % real): median regret 0.000 %, 100 % within 1 %, 0 infeasible, 0.39 CPU-s vs 7.62 s race-all |
| V5 | paper 1/N vs backtest engine daily correlation ≥ 0.99 | **holds** — A 1.000, B 0.993 |
| V6 | convex decisions before the holdout identical with and without holdout data | **holds** — max abs weight difference 0 in A, B, C (MIQP, reported only: also 0) |

### 2.2 Holdout performance (net of costs)

| Universe | Sessions | 1/N Sharpe [95 % CI] | 1/N CAGR / MaxDD | Best (Sharpe) | Worst (Sharpe) | Best-on-holdout DSR |
|---|---|---|---|---|---|---|
| A India | 245 | 0.28 [−1.62, 2.34] | 3.2 % / −14.6 % | equal_weight (0.28) | miqp_k10 (−0.94) | 0.35 |
| B US | 251 | 0.69 [−0.92, 2.74] | 10.3 % / −12.8 % | min_var (1.36) | cvar_l2 (0.39) | 0.79 |
| C global | 259 | 0.60 [−1.32, 2.59] | 6.7 % / −13.2 % | rl_allocator (0.65) | black_litterman_g5 (−0.49) | 0.51 |

Full tables per strategy: [report](artifacts/real/report.md); daily returns: `artifacts/real/<universe>/holdout_returns.csv`.

### 2.3 Paper trading over the holdout (V5) and alerts

| | Paper | Backtest engine | Daily corr. | Tracking error | Rebalances with an alert |
|---|---|---|---|---|---|
| A | +2.85 % | +3.04 % | 1.000 | 0.19 % p.a. | 9 / 12 (DataDrift 8, PredictionDrift 6) |
| B | +13.77 % | +10.93 % | 0.993 | 1.86 % p.a. | 6 / 12 (DataDrift 4, PredictionDrift 4) |

No PerformanceDrift fired over the holdout in either universe.

## 3. What it means

1. **The research conclusions survive the holdout.** Nothing beats 1/N (V1) — in India 1/N is the best of twelve
   strategies; in the US min-variance and HRP have the highest point Sharpe (1.36, 1.32 vs 0.69) with lower volatility,
   but their monthly excess over 1/N is not significant (p 0.87, 0.84) and the family-wise SPA p is 0.12. RL still
   behaves like 1/N (V3).
2. **V2 is a near miss in one cell.** India's min-variance, the research-best strategy there (Sharpe 0.99 in
   2016–2025), had a holdout Sharpe of −0.25, just below the 5 % quantile of its rolling one-year research Sharpes
   (−0.20). One of four checked cells outside a 90 % band is consistent with chance, but it is reported as
   pre-registered: the strategy that looked best in research was among the worst in India's holdout year.
3. **The router contract holds out of sample (V4).** On holdout-dated instances the learned router again meets every
   target at 5 % of race-all CPU; the safety net alone does as well, as in Phase 5.
4. **Paper trading tracks the engine (V5), with one gap to note.** In the US the paper book returned 2.8 points
   more than the engine (tracking error 1.9 % p.a.). The paper trader rebalances every 21 sessions from the holdout
   start, the engine every 21 sessions from the universe's first investable date, so they hold different weights
   between rebalances; in a year with high dispersion this is the likely cause. It was not decomposed further.
5. **The drift monitors are noisy on real data.** DataDrift fired at 8 of 12 rebalances in India and
   PredictionDrift at about half of them, with no performance consequence. This confirms the Phase 6 note: the PSI
   and IC thresholds need recalibration before they can page anyone (recorded as an open item; thresholds were not
   changed after seeing the holdout).

## 4. Deviations from the pre-registration

| Deviation | Why | Effect |
|---|---|---|
| V6 gates the convex strategies only; MIQP is reported | the pre-registration says "every convex strategy"; MIQP runs under a wall-clock limit, so its incumbent can depend on CPU load | none on the gate: MIQP also showed 0 difference |
| Router instances: the Phase 5 sampler's seed + 7 | the unmodified seed would reproduce the Phase 5 held-out synthetic draws (25 % of instances) | instances differ from Phase 5's; no tuning involved |
| Paper replay compares the champion account with the engine's 1/N run | as in Phase 6 (`paper_vs_backtest`) | — |

## 5. Open items (handed over at release)

* QOBLIB submission; hardware runs (needs credentials); a cloud staging environment; the demo video (script in
  `docs/DEMO.md`); DVC remote / feature store (ADR-05) — see `docs/ACCEPTANCE.md`.
* Recalibrate the DataDrift / PredictionDrift thresholds on the forward paper-trading period (not on the holdout).
* Manual review items in `docs/ACCEPTANCE.md` §3 and the owner's sign-off.

## Log

| When (IST) | What |
|---|---|
| 2026-12-02 | Phase 6 merged; branch `phase7`; pre-registration committed first (`9f01244`); `simulate_universe` factored out of the Phase 3 report (no behaviour change; Phase 3 quick still PASS). |
| 2026-12-02/03 | `pfo-phase7`, system-scale leakage test, `pfo-readme` + CI check, README v2, docs, workflow. Synthetic smoke (A, C, quick): gate PASS in 7 min 55 s. CI green on Linux (incl. the Phase 7 smoke and README check). |
| 2026-12-03 00:30 | Unlock request `fd00e37` pushed; GitHub processed the push ~20 min late; the holdout was opened 00:59 IST and the validation finished 01:22 IST (19:29–19:52 UTC); gate PASS; outputs and unlock record committed (`7b7cd40`). |
| 2026-12-03 | README regenerated from the new artifacts; model card, acceptance matrix, complete run log written. |
| 2026-12-03 | Windows CI hung once in the Phase 6 service drill (intermittent; passed on re-run); tests now dump all thread stacks and exit after 10 min. CI green on Linux, Windows and Docker (`1dab2b7`). |
| 2026-12-03 11:12 | **Owner's local run (Windows): PASS** (`check`, `phase7-smoke`, `readme-check`). Version 2.0.0, CHANGELOG; merged to `main`, tagged `v2.0.0`. |
