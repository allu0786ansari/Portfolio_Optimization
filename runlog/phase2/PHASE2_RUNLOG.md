# Phase 2 runlog — Signals & risk (proposal Weeks 6–8)

| | |
|---|---|
| Branch | `phase2` (from `main` @ `79f47a7`, after the Phase 1 merge) |
| Dates | 2026-12-01 |
| Exit gate (proposal §12) | *At least one forecaster passes the rank-IC admission rule* (CPCV mean rank IC > 0 with a bootstrap CI excluding 0, §7.1) |
| Result | **PASS on real data** — 17 of 42 (universe, horizon, forecaster) tests admitted, 12 of them learned models; **3 survive a Holm correction** over all 42 tests (workflow run [46668726479](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46668726479), [report](artifacts/real/report.md)) |
| How to run | [`PHASE2_HOW_TO_RUN.md`](PHASE2_HOW_TO_RUN.md) |
| Merged | into `main` on 2026-12-02, after the user's local run (its outputs are local-only: `reports/` is not committed) |

## 1. Environment

Cloud Linux sandbox (Python 3.12, uv 0.11.32) for development; real data on GitHub Actions
(`.github/workflows/phase2-real-data.yml`: download → curate → features → leakage suites → tests →
`pfo-phase2 --tsfm amazon/chronos-bolt-small` → commit outputs → exit-gate check). New locked
dependencies: LightGBM 4.7.0 (`ml` extra); chronos-forecasting 2.3.2 + transformers (new `tsfm` extra).

## 2. What was built

### 2.1 Week 6 — forecasting baseline (`src/pfo/signals/`)

| Module | What it does |
|---|---|
| `panel.py` | decision dates every 5 sessions; 16 asset features from the registry, **rank-Gauss transformed within each date** (no statistic spans dates) + 10 macro features z-scored on an **expanding** window; targets = compounded return of rows `t+lag+1 .. t+lag+h` minus the cross-sectional mean of the eligible names (timing contract, lag 1), plus a rank-Gauss version; only PIT-eligible names |
| `metrics.py` | per-date IC, rank IC, hit rate, top-minus-bottom quintile spread, IC decay (1–63 days); stationary-bootstrap CI and one-sided p (block = label overlap), Newey-West t; Holm adjustment; the admission rule |
| `models.py` | factor rules (12-1 momentum, low volatility, 5-day reversal) as honest baselines; Ridge and LightGBM with hyper-parameters chosen on an inner, **purged**, latest-dates validation split |
| `evaluate.py` | CPCV over decision dates (6 groups, 2 test → 15 splits, 5 paths), purge = embargo = label overlap (5 dates for h = 21); OOS score of a date = mean of the splits that test it; **point-in-time IC-weighted ensemble** (weights from rank ICs already realised at each date, shrunk 50 % to equal) |

### 2.2 Week 7 — sequence models, foundation model, conformal

| Module | What it does |
|---|---|
| `sequence.py` — PatchTST | channel-independent PatchTST (63 daily returns, 7-day patches, 2 encoder layers, d = 32), instance-normalised, multi-horizon head, one fit per CPCV split, early stopping on a purged inner split |
| `sequence.py` — Chronos | zero-shot Chronos-Bolt-small: median forecast price path → return from `t+lag` to `t+lag+h`; Chronos-2 output format also handled |
| `conformal.py` | split conformal on a **time-ordered** calibration window (only targets realised by the date), score→return mapping by a PIT slope, residuals scaled by `σ^κ·√h` with κ estimated per date; adaptive conformal inference (Gibbs & Candès 2021) |

### 2.3 Week 8 — risk package (`src/pfo/risk/`)

| Module | What it does |
|---|---|
| `covariance.py` | sample, Ledoit-Wolf, **analytical non-linear shrinkage** (Ledoit & Wolf 2020), PCA 3-factor, EWMA(63); evaluated by out-of-sample volatility of the global minimum-variance portfolio; PIT selection on trailing realised losses |
| `comoments.py` | sample and **single-factor** co-skewness / co-kurtosis, shrinkage between them, unique-index storage (i ≤ j ≤ k ≤ l), sparsification, portfolio moments from full or unique tensors |
| `regimes.py` | diagonal Gaussian HMM (own Baum-Welch, no extra dependency), **filtered** probabilities only, parameters refitted yearly on expanding windows, calm state first |
| `scenarios.py` | historical windows, stationary block-bootstrap 21-day scenarios, stress replays (taper tantrum 2013, China devaluation 2015, COVID 2020, rate shock 2022) |

### 2.4 Removed / replaced

`models/forecasting/` (v1 LSTM, ARIMA, Optuna tuning), `data/ingestion/feature_engineering.py`,
`tests/test_forecasting.py`, and the v1 scripts `models/rl_agent/{data_loader,baselines,compare_all}.py`
(they read the deleted `data/processed` files; superseded by `pfo-v1-baseline` / `pfo-phase1`). The
`/retrain/engineer-features` endpoint now materialises the feature registry.

## 3. Commands run and results

### 3.1 Offline / CI

```
ruff check . / mypy (48 files)     -> clean
pytest tests/leakage               -> 26 passed (11 Phase 0 + 8 Phase 1 + 7 Phase 2)
pytest tests                       -> 219 passed, 21 skipped (need data); real-data run: 236 passed
pfo-phase2 --source synthetic --quick  -> CI smoke on Linux and Windows
```

Phase 2 leakage tests: panel features unchanged when data after a cut is removed; targets exist only when
fully realised; CPCV training dates never within the purge distance of a test date; **noise canary** (random
targets → Ridge/LightGBM not admitted); **oracle canary** (a leaked future target → rank IC > 0.5); ensemble
weights and conformal intervals unchanged when outcomes after the realised horizon are altered; HMM
probabilities unchanged under truncation.

Build incident: the Phase 1 ignore rule `reports/` also matched `src/pfo/reports/`, so the first push lacked
`phase2.py` (CI caught it). The rule is now anchored (`/reports/`).

### 3.2 Real-data run ([46668726479](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46668726479))

Data 2010-01-04 → 2026-11-30; 780 decision dates per universe (2011-01-31 → 2026-11-25); 26 features;
runtime 13 min (PatchTST 82–151 s and Chronos 112–189 s per universe).

**Rank IC of the 21-day forecasts** (mean over dates; CI from the stationary bootstrap; ✅ = admitted):

| Forecaster | A nifty | B sp500 | C global |
|---|---|---|---|
| rule: 12-1 momentum | 0.038 ✅ | 0.027 | 0.029 |
| rule: low volatility | 0.013 | −0.031 | −0.012 |
| rule: 5-day reversal | 0.009 | −0.004 | 0.006 |
| Ridge | 0.015 | 0.037 ✅ | 0.023 |
| LightGBM | 0.027 ✅ | 0.028 | **0.041 ✅ (Holm p = 0.02)** |
| PatchTST | −0.004 | 0.006 | −0.004 |
| Chronos-Bolt-small (zero-shot) | 0.032 ✅ | 0.038 ✅ | 0.020 |
| IC-weighted ensemble | 0.035 ✅ | **0.050 ✅** | 0.037 ✅ |

**5-day forecasts:** admitted — A: LightGBM 0.030 (Holm p = 0.02), 5-day reversal 0.025 (Holm p = 0.02),
momentum, Ridge, ensemble; B: ensemble 0.028, LightGBM, Ridge, Chronos; C: reversal 0.022, momentum, ensemble,
LightGBM, Ridge. PatchTST is never admitted (|rank IC| ≤ 0.009).

**Conformal intervals** (best model per universe/horizon): 90 % target → 89.1–90.1 % realised, 80 % →
79.1–80.1 %; by volatility tercile mostly within ±1.5 pp of target (worst: 87.7 % for high-vol names, B 21-day) (after the κ-scaling fix; plain σ-scaling had
given 84 % / 90 % / 95 % on synthetic data). Mean 21-day 90 % width ≈ 22–24 % of price.

**Covariance** (OOS annualised GMV volatility, monthly, 252-day window):

| | sample | Ledoit-Wolf | non-linear | PCA-3 | EWMA-63 | PIT-selected |
|---|---|---|---|---|---|---|
| A | 13.2 % | 12.9 % | **12.8 %** | 13.4 % | 13.4 % | 12.9 % |
| B | 12.5 % | **12.1 %** | 12.2 % | 13.2 % | 12.5 % | 12.3 % |
| C | 10.7 % | **10.0 %** | 10.1 % | 10.6 % | 11.0 % | 10.1 % |

**Regimes:** risk-off 20 % (A), 35 % (B), 27 % (C) of days; next-day market volatility 21.7 % vs 12.6 %
(A), 23.4 % vs 11.3 % (B) — the filtered state separates volatility well; next-day *returns* were higher in
risk-off (rebounds), so the state is a risk signal, not a return signal.

**Co-moments** (30 names, last 252 days): split-half correlation of tensor entries — co-kurtosis 0.54–0.55
(sample) vs **0.61–0.73 (factor)**; co-skewness −0.16…0.02 (sample) vs −0.30…−0.02 (factor): **co-skewness
is not stable from one half-year to the next under either estimator**. Storage: 810,000 co-kurtosis entries
→ 40,920 unique; sparsification at 1e-3 removes almost nothing in A and C and 64 % of the entries in B.

**Stress (equal weight vs benchmark):** COVID 2020 −36.6 % vs −34.4 % (A), −32.9 % vs −33.4 % (B); 2022 rate
shock +2.6 % vs −0.3 % (A), −30.5 % vs −24.1 % (B). Bootstrap 21-day CVaR95 of equal weight: −7.3 % (A),
−8.6 % (B), −6.4 % (C).

### 3.3 What the numbers say

1. **There is cross-sectional signal, but it is small**: the best rank ICs are 0.03–0.05 (top-minus-bottom
   quintile ≈ 1–1.6 % per 21 days before costs). Typical for liquid large caps; it is not a strategy yet.
2. **Multiple testing matters**: 17 admissions at the per-test level, 3 after Holm over 42 tests (A 5-day
   LightGBM, A 5-day reversal, C 21-day LightGBM). Phase 3 should treat the others as candidates.
3. **The ensemble is the most consistent** (passes the rule in all 6 universe-horizons, best in B; it is reported but not counted as a separate test), as expected from
   averaging weak, partly independent signals.
4. **PatchTST adds nothing** at this data size (~20k samples per universe); **Chronos zero-shot** is admitted
   in 3 of 6 cases, but its pretraining may overlap the test period — weaker evidence (see §5).
5. **Low volatility is not a winner in excess-return terms** in these universes (negative in B and C) —
   consistent with the Phase 1 finding that min-variance does not beat 1/N on Sharpe in the US.
6. **Uncertainty is well calibrated**: conformal coverage is on target overall and across volatility levels.
7. **Risk**: shrinkage beats the sample covariance everywhere (−0.4 to −0.7 pp GMV volatility); co-kurtosis
   benefits from the factor structure; co-skewness is noise at a one-year window — a key input risk for
   the HUBO track (Phase 4).

## 4. Decisions taken

| Decision | Why |
|---|---|
| Cross-sectional targets (excess over the eligible universe) and rank-IC scoring | the optimiser allocates *across* names; market timing is a separate question (regimes) |
| One purge (largest horizon) for all horizons and models | every model is judged on identical splits |
| CPCV rather than walk-forward for admission | the proposal's admission rule; walk-forward deployment tests of admitted signals come with the Phase 3 optimisers |
| Holm-adjusted p-values reported next to the per-test rule | 42 tests at 5 % would produce ~2 false admissions by chance |
| Own Gaussian HMM instead of hmmlearn | no compiled dependency on Windows/Python 3.13, ~100 lines, causal by construction |
| Conformal widths scaled by `σ^κ` with κ estimated per date | plain σ-scaling over-covered volatile names and under-covered calm ones |
| Chronos zero-shot only (no fine-tuning) | CPU budget; fine-tuning a TSFM inside CPCV is deferred |
| Co-skewness kept in the package despite its instability | the HUBO track needs it; Phase 4 must test robustness to this noise explicitly |

## 5. Not done here / handed to later phases

* Chronos fine-tuning, TimesFM / Moirai, Temporal Fusion Transformer — deferred (CPU cost, small expected gain).
* Pretraining-overlap check for Chronos (re-test on data after the model's release date only).
* Walk-forward (deployment) test of admitted signals and their use as μ in robust mean-variance and
  Black-Litterman with conformal widths as view uncertainty — **Phase 3**.
* Regime-conditioned risk models and strategy selection — Phase 3.
* Co-skewness robustness (longer windows, stronger shrinkage, factor co-skewness with more factors) — Phase 4.
