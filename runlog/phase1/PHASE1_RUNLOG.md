# Phase 1 runlog — Data platform & backtester (proposal Weeks 3–5)

| | |
|---|---|
| Branch | `phase1` (from `main` @ `2730301`, after the Phase 0 merge) |
| Dates | 2026-12-01 |
| Exit gate (proposal §12) | *1/N and min-variance reproduce reference statistics* |
| Result | **PASS on real data**, on GitHub (workflow run [46645898021](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46645898021), [report](artifacts/real/report.md)) and on the user's Windows 11 / VS Code machine: event engine = vectorised reference = Phase 0 simulator to **6.7e-16** on universes A and B |
| Merged | into `main` on 2026-12-01 |
| How to run | [`PHASE1_HOW_TO_RUN.md`](PHASE1_HOW_TO_RUN.md) |

## 1. Environment used for the build

* Cloud Linux sandbox, Python 3.12, uv 0.11.32, `uv.lock` (adds pandera 0.36.0, exchange-calendars 4.13.4;
  pandas 3.1.1). Yahoo Finance is not reachable from the sandbox, so all real-data steps ran on GitHub
  Actions (`.github/workflows/phase1-real-data.yml`), which commits its outputs to `artifacts/real/`.
* CI on every push: Ubuntu (ruff, mypy, leakage suites, tests, Phase 0 + Phase 1 smoke runs), Windows
  (`tasks.ps1 install / check / phase0-smoke / phase1-smoke` under PowerShell), Docker build + smoke.

## 2. What was built

### 2.1 Week 3 — data platform

| Module | What it does |
|---|---|
| `pfo.calendars` | NSE (`XBOM`) / NYSE (`XNYS`) sessions, **UTC close instants** (NSE 10:00 UTC; NYSE 21:00/20:00 UTC with DST), union calendar, decision instants, `asof_align` (point-in-time join on publication times) |
| `pfo.data.universes` | candidate **pools**: Nifty 77 names, S&P 76 names, incl. former members still listed (YESBANK, ZEEL, IDEA, BHEL, GE, INTC, C, T, WBA, XRX …); FX and macro series with their publication rules; curated specs A/B/C |
| `pfo-download` | fresh download of pools + price indices + **total-return ETF proxies** (NIFTYBEES.NS, SPY) + USD/INR + 7 macro series; `_manifest.json` (SHA-256 per file, keys are relative paths) |
| `pfo.data.quality` | per-series repairs, each counted and dated: off-calendar rows, isolated bad ticks, burn-in truncation, corporate-action-like jumps (neutralised + 21-session quarantine), gaps (≤5 filled), causal stale flag; Abdi–Ranaldo spread estimator |
| `pfo.data.contracts` | pandera contracts for raw OHLCV, price/non-negative/boolean panels and the eligibility mask (≤ K names, never without a price) |
| `pfo-curate` | universes **A** (nifty, NSE, INR, K=30), **B** (sp500, NYSE, USD, K=30), **C** (global, NSE∪NYSE, USD, 30+30); month-end **point-in-time eligibility** (top-K by 63-session median traded value, ≥ 252 sessions of history, priced, not stale/quarantined); static "today's top-K" mask for the survivorship test; dataset cards with input/output SHA-256 |
| DVC (optional) | `tasks.ps1 data-version`: local remote `..\pfo-dvc-store` (tested in a scratch repo) |

### 2.2 Week 4 — feature registry

`pfo.features.registry` + `pfo-features`: versioned `FeatureSpec`s; each materialisation stores the hash of
the recipe's source code, parameters and curated data; reusing a cache produced by different code without a
version bump is an error. Sets: `price_basic@v1` (Phase 0 features on curated base-currency prices),
`risk_liquidity@v1` (vol, log ADV, spread, 12-1 momentum, reversal, downside vol), `macro@v1` (VIX, India
VIX, US 10y/3m, term spread, DXY/gold/oil/USDINR 21-day returns).

The macro join is on **publication instants**: US data of day *t* is not known at the NSE close of day *t*
(10:00 UTC), and VIX settles 15 minutes after the NYSE close, so even a US decision at the close uses the
previous day. This replaces v1 `macro_features.py`, which joined by date (look-ahead for Indian assets).

### 2.3 Week 5 — backtester and statistics

| Module | What it does |
|---|---|
| `pfo.backtest.events` | **share-based event engine**: cash and shares in base currency; each order executes on the asset's **own exchange's** next session (open by default, or close); orders sized at decision (realistic) or at execution (validation); suspension and forced exit after 10 priceless rows; never trades at the decision close (lag ≥ 1) |
| `pfo.backtest.costs` | `MarketImpactCostModel`: commission (NSE 12 bps: STT + stamp + fees; US 1 bp) + ½ spread + k·σ·√(Q/ADV); `.scaled()` for sensitivity |
| `pfo.backtest.reference` | independent vectorised engine (closed-form buy-and-hold between rebalances) — validation only |
| `pfo.backtest.cpcv` | combinatorial purged CV: N=10, k=2 → 45 splits, 9 paths, purge 5 / embargo 21 |
| `pfo.backtest.stats` | PSR, DSR, PBO (CSCV), Hansen SPA (stationary bootstrap) with calibration tests |
| `pfo.strategies` | `History.eligible`; EW, InverseVol, MinVariance, MarkowitzV1 allocate only inside the PIT universe; the runner zeroes any ineligible weight |
| `pfo-phase1` | the report: exit gate, 10-configuration family on the event engine, cost sensitivity, survivorship, PBO/DSR/SPA/CPCV |

### 2.4 Removed / replaced

`data/ingestion/fetch_data.py`, `data/ingestion/macro_features.py` (deleted); the `/retrain/fetch-data`
endpoint now runs `download` + `curate`. `feature_engineering.py` stays until the Phase 2 forecasters replace
the v1 LSTM.

## 3. Commands run and results

### 3.1 Offline (synthetic) — sandbox and CI

```
ruff check .            -> All checks passed
mypy                    -> Success: no issues found in 35 source files
pytest tests/leakage    -> 19 passed (11 Phase 0 + 8 Phase 1)
pytest tests            -> 199 passed, 21 skipped (data-dependent)
pfo-phase1 --source synthetic --quick   -> exit gate PASS (|diff| 8.9e-16)
```

Calibration (from `tests/unit/test_phase1_backtest.py` and the build session): PSR false-positive rate
6.4 % at 5 % (1,000 null series); best-of-50 noise strategies: PSR > 0.95 in 90 %, **DSR > 0.95 in 0 %**;
PBO 0.64 on pure noise, 0.01 with one real edge; SPA size 4–6 % at 5 % for n ≥ 2,000 (8 % at n = 500 with
mean block 10 — slightly liberal on short samples).

Leakage suite additions (`tests/leakage/test_phase1_leakage.py`): curated prices / eligibility / FX /
benchmark unchanged when data after a cut is removed (A and C); macro and price features unchanged under
truncation; event-engine NAV unchanged when future prices are scrambled (open and close execution);
decisions unchanged when future returns are shuffled.

### 3.2 Real-data runs (GitHub Actions)

| Run | Commit | Outcome | What it taught us |
|---|---|---|---|
| [46633575189](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46633575189) | `5384968` | ❌ curate | `exchange_calendars` 4.13 has NSE holidays only to **2026-12-31**; extending to a month-end raised. → calendar bounds are clamped; later weekdays are sessions with a warning. |
| [46635237179](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46635237179) | `5f9c355` | ❌ real-data tests | (a) **VEDL.NS −65 % on 2026-04-30** is Vedanta's demerger (Yahoo does not adjust Indian spin-offs) and was booked as a loss → all post-burn-in moves beyond ±60 % (and split-sized falls) are now neutralised and quarantined; 40–60 % falls stay real and flagged (YESBANK −56 %). (b) Universe C ended on 2026-12-01, which had an NSE close but no NYSE close yet (run at 11:20 UTC) → no US name was eligible on the last row; the calendar now ends where every exchange has reported. |
| [46636764242](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46636764242) | `1221a78` | ✅ | First complete report. Its benchmark was the **price** index (no dividends) while stock returns are dividend-adjusted, which flattered every strategy by ~1–2 %/yr (SPA vs index p = 0.016 / 0.000 / 0.001). |
| [46638650593](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46638650593) | `a5234e7` | ✅ | Total-return benchmarks (NIFTYBEES.NS, SPY). |
| local Windows run | `8d110e4` | ⚠️ interrupted | The download looked hung: four dead tickers each took 30 s of retries. Two were renames — `LTIM`→`LTM` (2026-02-27), `TATAMOTORS`→`TMPV` (2025-10-24, plus the demerged `TMCV`); HDFC Ltd and WBA are gone. → renamed symbols used; gone names no longer requested (listed as survivorship gaps); an empty answer is retried once; progress counter; documented demergers (Tata Motors −40 % on 2025-10-14, below the automatic threshold) neutralised. |
| [46645898021](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46645898021) | `8d94d45` | ✅ **final** | 164 series, **0 failures**, all pool names loaded. Outputs in [`artifacts/real/`](artifacts/real/). |

Final run: 164 series downloaded (2010-01-04 → 2026-12-01), **no failures**; HDFC Ltd (merged 2023) and
Walgreens (private 2025) are listed under `not_downloaded` as known survivorship gaps. Tests with data:
**219 passed**; leakage suites **19 passed**; Phase 0 leakage scan on real data passed.

### 3.2a Local run on Windows 11 / VS Code (user, 2026-12-01)

`tasks.ps1 data → curate → features → test → phase1-report` on Python 3.13.3 (uv 0.13.10): **223 passed**
(including the real-data checks, nothing skipped), coverage 86 %; exit gate **PASS** (6.66e-16 on A and B,
C 7.2e-3 informational); report in 114 s. The local numbers match the GitHub run.

### 3.3 Data quality on real data (`artifacts/real/<universe>/quality.json`)

| | A nifty | B sp500 |
|---|---|---|
| names loaded / pool | 77 / 77 | 75 / 75 |
| ever eligible | 70 | 66 |
| first investable | 2011-01-31 | 2010-12-31 |
| bad ticks repaired | 0 | 0 |
| start truncated | 1 (NESTLEIND +76 % on 2010-01-08 — the Phase 0 open item) | 0 |
| documented corporate actions neutralised | 2 (TMPV −40 % on 2025-10-14, Tata Motors CV demerger; VEDL −65 % on 2026-04-30, Vedanta demerger) | 0 |
| benchmark repairs | NIFTYBEES 1:10 unit split shown by Yahoo as −90 % (2019-12-19) and +897 % (2019-12-23): both neutralised | none |
| large moves kept and flagged | 5 (YESBANK −56 %/+45 %/+58 % in March 2020, PNB +46 %, INDUSINDBK +45 %) | 4 (NFLX +42 %, AMD +52 %, XRX +43 %/−40 %) |
| off-calendar rows dropped | ~12 per NSE name — mostly Diwali *Muhurat* sessions (e.g. 2017-10-19, 2024-11-01, 2025-10-21) that Yahoo records and the exchange calendar lists as holidays | 0 |
| short gaps filled | ~8 per NSE name (e.g. 2010-11-05, 2024-01-20 special session) | 0 |

### 3.4 Phase 1 report on real data (`artifacts/real/report.md`)

Settings: monthly rebalance (21 sessions), next-session open, orders sized at decision, full cost model,
evaluation 2011 → 2026-11 (186–197 decisions per universe). Sharpe ratios are net of costs.

| Universe | Equal weight | Min-var 252/20 % | Markowitz v1 | Best config | Benchmark (TR) | Price index |
|---|---|---|---|---|---|---|
| A nifty (INR) | 0.77 | 1.02 | **1.05** | markowitz_v1 | 0.79 | 0.69 |
| B sp500 (USD) | **0.88** | 0.79 | 0.86 | min_var_126_cap20 0.90 | 0.84 | 0.73 |
| C global (USD) | 0.85 | 0.80 | **0.92** | markowitz_v1 | 0.78 | 0.67 |

| Universe | PBO | SPA vs 1/N (p) | SPA vs TR benchmark (p) | CPCV "pick IS best" (mean path Sharpe) | Survivorship: EW CAGR, PIT → static |
|---|---|---|---|---|---|
| A | 0.10 | 0.53 | 0.097 | 1.05 | 13.4 % → 20.3 % (+6.9 %/yr) |
| B | **0.89** | 0.62 | 0.052 | 0.74 (< EW 0.88) | 16.4 % → 23.5 % (+7.1 %/yr) |
| C | 0.41 | 0.69 | 0.022 | 0.81 | 12.3 % → 18.8 % (+6.5 %/yr) |

What the numbers say:

1. **No classical configuration beats 1/N with statistical confidence** in any universe (SPA vs equal weight
   p = 0.53–0.69). Markowitz/min-var look better in A and C, but the difference is within noise.
2. **Selecting the in-sample best is close to useless in the US** (PBO 0.89; the CPCV selection procedure
   earns 0.74 against 0.88 for plain 1/N). In India the ranking is stable (PBO 0.10), which is why the
   selected strategy holds up there.
3. **Survivorship bias is large**: holding today's 30 most liquid names over the whole history adds
   6.5–7.1 %/yr CAGR to equal weight (Sharpe 0.77 → 1.12 in A, 0.88 → 1.18 in B). Phase 0's S&P equal-weight
   Sharpe of 1.42 is the clearest example; the PIT figure is 0.88.
4. **Costs matter for short look-backs**: min-var with a 63-day window (6–8× annual turnover) loses
   0.07–0.18 Sharpe between the cost-free and the realistic run and up to 0.36 at 2× costs
   (C: 0.94 → 0.76 → 0.58); equal weight loses 0.02–0.04 at 1×.
5. **Dividends**: against the price index every strategy "beat the market" with p ≤ 0.016; against total-return
   ETF proxies the evidence weakens to p = 0.022–0.097. Phase 2+ comparisons use the total-return series.
6. DSR of the best configuration is 1.00 in all three universes. DSR tests "Sharpe > 0 after the number of
   trials"; long-only equity clears that easily. It is not a test against 1/N — SPA is.

These results are the hurdle for Phase 2 (signals) and Phase 3 (optimisers/RL): a new method must beat
1/N on the PIT universe, net of the same costs, with SPA/PBO evidence — not just a higher point Sharpe.

## 4. Decisions taken

| Decision | Why |
|---|---|
| Feast replaced by a file-based versioned registry | Feast needs a registry service and online store, is awkward on Windows and joins by date; our joins must use UTC publication times across exchanges |
| Liquidity-ranked PIT eligibility instead of official constituents | official historical constituents need a licensed source; the mask interface stays the same when one is plugged in |
| Regional quotas in C (30 + 30) | a single USD traded-value ranking would select only US names |
| FX joined as of the decision instant | the USD/INR close is published after the NYSE close; using it would leak ~2 hours |
| Corporate-action-like jumps neutralised (prices × f, volume ÷ f) | Yahoo leaves Indian demergers unadjusted; back-adjustment keeps returns before the break, traded value and liquidity ranks unchanged; quarantine keeps the name out of new portfolios for 21 sessions |
| Spike repair uses the next session | a bad tick is recognisable only when it reverses; the leakage tests therefore compare curated data up to one session before the cut (the decision lag covers it) |
| Total-return ETF proxies as benchmarks | stock returns are dividend-adjusted; price indices understate the benchmark by 1–2 %/yr |
| Exit-gate check on A and B only | C executes each leg on its own exchange's sessions, which weight engines cannot express (difference 7.6e-3, reported for information) |
| Validation uses prices carried after a series ends | delisting policy (suspension/forced exit) exists only in the event engine and is unit-tested separately |

## 5. Not done here / handed to later phases

* Official PIT index constituents and delisted companies (licensed data) — the pools still miss names that
  disappeared from Yahoo (HDFC Ltd, WBA, …); survivorship is reduced, not removed.
* Corporate actions beyond the documented list (`KNOWN_CORPORATE_ACTIONS`) are caught only by the ±60 % rule;
  a licensed corporate-actions feed would replace both.
* `exchange_calendars` NSE holidays end on 2026-12-31: upgrade the package in January 2027 (until then
  weekdays are used after that date, with a warning).
* NIFTY 50 TRI itself is not on Yahoo; NIFTYBEES carries the ETF's expense ratio and tracking error.
* Cost-model calibration against real fills (Phase 6 paper trading); borrow/short costs (Phase 3 long-short).
* Intraday/next-open execution for C uses each exchange's own open; FX for that execution is the as-of rate.
* Forecasting signals, conformal intervals, regimes and risk models — Phase 2.
* `feature_engineering.py` and the v1 LSTM — replaced in Phase 2.
