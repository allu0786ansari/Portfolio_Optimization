# Phase 1 — How to run (Data platform & backtester)

This guide covers **Phase 1 only**: fresh download of the Phase 1 data set,
curation of the three universes, the feature registry, the event-driven
backtester and the Phase 1 report with its exit gate. Phase 0 steps are in
`runlog/phase0/PHASE0_HOW_TO_RUN.md` and do not need to be repeated.

Platform: **Windows 10/11 + VS Code + PowerShell** (Linux/macOS: `make <task>`
instead of `.\tasks.ps1 <task>`). Docker is **not** needed for Phase 1.

What Phase 1 replaces:

| Old | Replaced by (Phase 1) |
|---|---|
| 20 + 20 fixed v1 tickers (today's mega caps → survivorship bias) | candidate **pools** (~75 + ~75 names incl. former index members) + point-in-time eligibility |
| `data/ingestion/fetch_data.py` (deleted) | `pfo-download` (pools + benchmarks + FX + macro, fresh, manifest with SHA-256) |
| `data/ingestion/macro_features.py` (deleted; joined US data to Indian dates by date → look-ahead) | `macro@v1` feature set: as-of join on real UTC publication times |
| Feast feature store (proposal v1) | lightweight versioned registry `pfo-features` (`data/features/<universe>/<name>@v<k>`) |
| weight-based Phase 0 simulator for headline numbers | share-based **event engine**: per-exchange sessions, next-open execution, commission + spread + square-root impact |
| single walk-forward Sharpe | CPCV paths, PSR/DSR, PBO (CSCV), Hansen SPA |

---

## 1. Prerequisites and code

Same tools as Phase 0 (Git, VS Code, Python 3.12, uv). Then:

```powershell
cd Portfolio_Optimization
git fetch origin
git checkout phase1          # after the merge: git checkout main
git pull
.\tasks.ps1 install          # adds pandera + exchange-calendars to .venv (uv.lock)
```

## 2. Offline checks (synthetic data, ~3 min)

```powershell
.\tasks.ps1 check
```

VS Code: *Ctrl+Shift+B*. Expect ruff and mypy clean, the leakage suites passing
(**19 tests**: 11 Phase 0 + 8 Phase 1) and the full suite passing; tests that need
downloaded data are skipped at this point.

Quick end-to-end run without internet (synthetic download → curate → backtests → statistics):

```powershell
.\tasks.ps1 phase1-smoke          # ~1 min -> reports\phase1\synthetic\report.md
```

The report must say **Engine validation … PASS**. Synthetic numbers prove the plumbing only.

## 3. Fresh download, 2010-01-01 → today (~3–4 min)

```powershell
.\tasks.ps1 data
```

* Deletes `data\raw\` (prices, `fx\`, `macro\`, manifest) and downloads daily data from **2010-01-01 to
  today** (Yahoo end date is exclusive, so today's close is included when it exists): the Nifty pool
  (77 names) and S&P pool (75 names), the price indices `^NSEI` and `^GSPC`, their total-return proxies
  `NIFTYBEES.NS` and `SPY` (ETF adjusted closes include dividends, like the stock data), USD/INR
  (`INR=X`) and 7 macro series (VIX, India VIX, 10y and 3m US yields, dollar index, gold, oil).
  About 165 series; each log line shows a counter `[k/165]`.
* Lines with `NOTE:` (e.g. NESTLEIND +76 % on 2010-01-08, VEDL −65 % on 2026-04-30, NIFTYBEES on
  2019-12-23) are raw-data oddities. They are **not errors**: `curate` repairs, neutralises or quarantines
  them and lists each one in `quality.json` / `card.json`.
* Renamed tickers are downloaded under their new symbols (`LTM.NS` ← LTIM, `TMPV.NS` ← TATAMOTORS, plus
  the demerged `TMCV.NS`). Companies Yahoo no longer serves (HDFC Ltd, Walgreens) are not requested; they are
  listed under `not_downloaded` in `data\raw\_manifest.json` as known survivorship gaps.
* A ticker that returns no data is skipped after one retry (~2 s). Exit code 1 only if a **price index or
  FX** series failed — then run it again (Yahoo rate limits).
* **Don't stop it with Ctrl+C**: the fresh download deletes the old files first. If it was interrupted,
  continue with `.\tasks.ps1 data --resume` (keeps the files already downloaded, fetches the rest).
* Other start dates: `.\tasks.ps1 data --start 2005-01-01` (the NSE calendar goes back to 1997).
* Phase 0's 20 + 20 names are a subset of the pools, so Phase 0 tasks keep working on this data.

## 4. Curate universes A / B / C (~1 min)

```powershell
.\tasks.ps1 curate
```

Writes `data\curated\nifty\`, `data\curated\sp500\`, `data\curated\global\`:

| Universe | Calendar | Currency | Size |
|---|---|---|---|
| A `nifty` | NSE sessions | INR | top 30 of the Nifty pool |
| B `sp500` | NYSE sessions | USD | top 30 of the S&P pool |
| C `global` | union of NSE + NYSE (holidays carried, never dropped) | USD (NSE prices at the last USD/INR fix published before the decision) | 30 + 30 |

Eligibility is recomputed on every month-end from data known that day: the most liquid names
(63-session median traded value) with ≥ 252 sessions of history, a price and no stale run.
Check the log lines `eligible/day median 30` (60 for C) and the quality summary
(bad ticks repaired, truncated starts, flagged jumps, stale sessions). Each folder has a
`card.json` (inputs/outputs SHA-256, parameters, limitations) and `quality.json` (per asset).

## 5. Materialise features (~1 min)

```powershell
.\tasks.ps1 features
```

Writes `price_basic@v1`, `risk_liquidity@v1`, `macro@v1` per universe to `data\features\<universe>\`
with a JSON next to each file (code hash, parameter hash, data hash). A second run is a cache hit.

## 6. Tests with real data

```powershell
.\tasks.ps1 test
```

The data-dependent tests now run too (`tests\unit\test_phase1_real_data.py`: universes usable,
exchange holidays absent, C holds 30 + 30 names in USD, the Phase 0 NESTLEIND bad tick is handled).

## 7. Phase 1 report and exit gate (~2–5 min)

```powershell
.\tasks.ps1 phase1-report         # -> reports\phase1\real\report.md + summary.json
```

* **Exit gate:** "1/N and min-variance reproduce reference statistics" — the share-based event
  engine, an independent vectorised reference engine and the Phase 0 simulator must agree to
  1e-9 on daily returns for A and B. The command exits with code 1 if not.
* Then, per universe: the 10-configuration classical family on the event engine (next-session
  open, orders sized at decision, realistic costs), cost sensitivity (0x/0.5x/1x/2x),
  survivorship comparison (point-in-time vs "today's top 30"), and PBO / deflated Sharpe /
  Hansen SPA / CPCV across the family.
* Faster variants: `.\tasks.ps1 phase1-report --quick` (4 strategies), `--universe A B`,
  `--execution close`.

VS Code: *Terminal → Run Task → "Phase 1: …"* has the same tasks.

## 8. Optional: version the data with DVC

```powershell
.\tasks.ps1 data-version
```

Initialises DVC (once), sets a local remote in `..\pfo-dvc-store`, tracks `data\raw` and
`data\curated` and pushes. Commit the printed `.dvc` files if you want the snapshot in Git.
The dataset cards' SHA-256 hashes identify a snapshot even without DVC.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `curated data missing` / `card.json not found` | run `.\tasks.ps1 curate` (after `data`) |
| `fx\USDINR.parquet missing` while curating C | the download ran with `--no-extras`; run `.\tasks.ps1 data` again |
| `cached features were produced by different code` | a feature recipe changed without a version bump: bump `FeatureSpec.version` or run `.\tasks.ps1 features --force` |
| `pandera.errors.SchemaErrors` during `curate` | a raw file violates its contract (shown in the message); re-download, and report the ticker if it persists |
| Download stops with HTTP 429 / empty frames | Yahoo rate limit: wait a few minutes, rerun `.\tasks.ps1 data` |
| Report run is slow | `--quick` and/or `--universe A` |
