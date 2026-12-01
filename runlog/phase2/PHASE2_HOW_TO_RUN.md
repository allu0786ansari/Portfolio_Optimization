# Phase 2 — How to run (Signals & risk)

This guide covers **Phase 2 only**: return forecasters with uncertainty, their out-of-sample admission
test, and the risk-model package. It reuses the Phase 1 data platform (download → curate → features); if
you already ran Phase 1 today you can skip step 3.

Platform: **Windows 10/11 + VS Code + PowerShell** (Linux/macOS: `make <task>` instead of
`.\tasks.ps1 <task>`). Docker is **not** needed.

What Phase 2 replaces:

| Old (v1) | Replaced by (Phase 2) |
|---|---|
| `models/forecasting/` — per-ticker LSTM and ARIMA, next-day return, RMSE / direction accuracy (deleted) | cross-sectional forecasters (rules, Ridge, LightGBM, PatchTST, Chronos zero-shot, ensemble) judged by **rank IC** out of sample with CPCV |
| `data/ingestion/feature_engineering.py`, `data/processed/` (deleted) | the Phase 1 feature registry (`pfo-features`) |
| `models/rl_agent/data_loader.py`, `baselines.py`, `compare_all.py` (deleted) | `pfo-v1-baseline` (Phase 0), `pfo-phase1` |
| Ledoit-Wolf only | 5 covariance estimators + point-in-time selection; co-skewness/co-kurtosis; HMM regimes; scenarios |

---

## 1. Get the code

```powershell
git checkout main; git pull           # main has Phase 0 + 1
git fetch origin
git checkout phase2                   # after the merge: stay on main
git pull
.\tasks.ps1 install                   # adds LightGBM + Chronos (tsfm extra) to .venv
```

## 2. Offline checks (~3 min)

```powershell
.\tasks.ps1 check
.\tasks.ps1 phase2-smoke              # ~1-2 min -> reports\phase2\synthetic\report.md
```

`check` runs the leakage suites (Phase 0 + 1 + 2, including a *noise canary* — learned models must **not**
pass the admission rule on random targets — and an *oracle canary* — a leaked future target must be found).
Synthetic numbers prove the plumbing only.

## 3. Data (skip if Phase 1 data from today is present)

```powershell
.\tasks.ps1 data        # ~3-4 min
.\tasks.ps1 curate
.\tasks.ps1 features
```

## 4. Phase 2 report and exit gate (~30-60 min)

```powershell
.\tasks.ps1 phase2-report             # -> reports\phase2\real\report.md + summary.json
```

* The first run downloads the Chronos-Bolt-small weights (~200 MB) from Hugging Face into your user cache.
  To skip the foundation model (faster, no download): `.\tasks.ps1 phase2-report --tsfm none`.
* Per universe (A nifty, B sp500, C global) and horizon (5 and 21 sessions):
  * **signal leaderboard** — rank IC with a 95 % bootstrap CI, Holm-adjusted p-value, CPCV path range,
    ICIR, hit rate, top-minus-bottom quintile spread, IC decay;
  * **admission** — *CPCV mean rank IC > 0 and CI excluding 0* (proposal §7.1);
  * **conformal intervals** for the best model — coverage at 80 % / 90 % (static and adaptive), overall and
    by volatility tercile;
  * **risk models** — out-of-sample GMV volatility of 5 covariance estimators and the PIT selection,
    regimes (HMM, filtered probabilities), co-moment stability and storage, stress windows, bootstrap VaR/CVaR.
* **Exit gate:** at least one forecaster admitted. The first section of the report says PASS/FAIL and how
  many admissions survive a Holm correction over all tests.
* Faster variants: `--universe A`, `--horizons 21`, `--patchtst-epochs 3`, `--quick`.

VS Code: *Terminal → Run Task → "Phase 2: …"*.

## 5. Where the outputs are

| File | Content |
|---|---|
| `reports\phase2\real\report.md` | the report |
| `reports\phase2\real\summary.json` | every number in the report |
| `reports\phase2\real\<universe>\signals_h5.csv`, `signals_h21.csv` | leaderboard rows |
| `reports\phase2\real\<universe>\ensemble_scores_h*.csv` | out-of-sample ensemble scores (date × ticker) |
| `reports\phase2\real\<universe>\covariance_oos_vol.csv` | per-date GMV volatility by estimator |
| `reports\phase2\real\<universe>\regime_probs.csv` | filtered regime probabilities |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `chronos_… skipped (OSError …)` in the log | no internet / Hugging Face blocked: the report continues without Chronos; or use `--tsfm none` |
| `ModuleNotFoundError: lightgbm` / `chronos` | run `.\tasks.ps1 install` again (new extras) |
| `curated data missing` | `.\tasks.ps1 data`, `curate`, `features` (step 3) |
| `cached features were produced by different code` | `.\tasks.ps1 features --force` |
| Very slow on a laptop | `.\tasks.ps1 phase2-report --tsfm none --patchtst-epochs 3` |
