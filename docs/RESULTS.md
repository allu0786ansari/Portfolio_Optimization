# Results report — Portfolio Optimization Engine v2

*Consolidated analysis of every experiment in Phases 0–7 (v2.0.0, December 2026).*
*Every number comes from a committed artifact in `runlog/phaseN/artifacts/real/`; figures are drawn from the
same files by `pfo-figures`, and the README's result blocks by `pfo-readme`. Strategy returns are net of
commission, half-spread and square-root market impact, executed at the next open.*

---

## Executive summary

1. **The v1 result was an artefact of how it was tested.** v1 reported an RL Sharpe of 1.47 vs 1.24 for
   equal weight, with p = 4×10⁻²². With look-ahead removed and non-overlapping windows, the same agent trails
   equal weight in both markets (ΔSharpe −0.08 and −0.23, p = 0.58 and 0.14) and wins 8–9 of 27 folds.
2. **Nothing beats 1/N after costs and multiple-testing control** — not ten convex and MIQP optimisers, not
   signal-fed variants, not RL — on a ten-year walk-forward research window (SPA p = 0.66–0.83) or on a
   locked one-year holdout opened once (SPA p = 0.12–0.92). Every one of the 33 non-1/N research Sharpe
   intervals contains 1/N's Sharpe.
3. **What the optimisers do deliver is lower risk**: min-variance cuts volatility by 23–28 % and maximum
   drawdown by 7–13 points versus 1/N on the research window, at similar or lower Sharpe.
4. **Research rankings were a poor guide to the holdout year** in India and the US (rank correlation +0.08
   and −0.08); the global universe kept its ordering (+0.80). India's research-best strategy (min-variance)
   was among the worst there — the one pre-registered prediction that failed.
5. **Quantum and quantum-inspired solvers showed no advantage at sizes that fit a simulator**; classical
   post-processing brings every sampler — random sampling included — to a 0 % median gap.
6. **The hybrid solver router meets its quality targets at ~5 % of the CPU of racing all solvers**, on its
   held-out set and on holdout-dated instances; the classical safety net alone matches it.
7. **The platform runs as a monitored service**: p99 71 ms against a 250 ms SLO at 40 req/s, 0 errors,
   8/8 drills, paper trading tracking the backtest engine (daily correlation 0.993–1.000). The statistical
   promotion gate promoted nothing — and for the one challenger an unadjusted test would have promoted
   (India's min-variance), the holdout proved the gate right.

---

## 1. Questions and experimental design

### 1.1 Research questions

| RQ | Question | Where answered |
|---|---|---|
| RQ1 | Do modern classical optimisers, fed by walk-forward signals, beat 1/N after costs? | Phase 3, Phase 7 (V1) |
| RQ2 | Does a redesigned RL allocator beat mean-variance on the same signals? | Phase 3, Phase 7 (V3) |
| RQ3 | Where, if anywhere, are quantum or quantum-inspired solvers competitive on discrete portfolio problems? | Phase 4 |
| RQ4 | Can a learned solver router give best-of-breed quality with bounded regret and cost? | Phase 5, Phase 7 (V4) |
| RQ5 | Can the system run continuously with monitored drift and safe automated promotion? | Phase 6, Phase 7 (V5) |

### 1.2 Universes

| Universe | Market | Currency | Candidate pool (incl. former members) | Ever eligible | Names held (k) | Data |
|---|---|---|---|---|---|---|
| A | India (NSE) | INR | 77 | 71 | 30 | 2010-01 → 2026-12 |
| B | US (NYSE/Nasdaq) | USD | 75 | 66 | 30 | 2010-01 → 2026-12 |
| C | Global (A ∪ B) | USD | 152 | 137 | 60 | 2010-01 → 2026-12 |

Eligibility is point-in-time (listing age, liquidity, price coverage); India is converted to USD for C with
the day's FX rate.

### 1.3 Protocol

| Element | Choice |
|---|---|
| Timing | decide at the close of day *t* with rows ≤ *t*; trade at the next open of each asset's own exchange |
| Rebalancing | every 21 sessions, long-only, fully invested |
| Costs | commission + half-spread + square-root market impact (calibrated from traded value) |
| Signals | Ridge, LightGBM, Chronos-Bolt and rules; retrained every January on past data with purge and embargo |
| RL | PPO, walk-forward folds starting 2016, 2018, 2020, 2022, 2024; 3 seeds × 20,000 steps |
| Research window | 2016-01 → 2025-11 (Phase 3) |
| Holdout | 2025-12-01 → 2026-11-30, SHA-locked in Phase 0, opened once in Phase 7 under `config/validation_prereg.json` |
| Statistics | stationary-bootstrap Sharpe CIs (block 21); Newey-West paired monthly tests; Hansen SPA; deflated Sharpe; PBO and CPCV; Holm for families |
| Pre-registration | quantum benchmark (`24e3e187…`), router (`beb7c9ee…`), holdout validation (`610cb070…`) |
| Leakage control | timing contract; leakage suite in CI on every push; system-scale test that decisions before a date do not change when later rows are appended |

---

## 2. Phase 0 — auditing v1

| | v1 claim | Corrected · India | Corrected · US |
|---|---|---|---|
| Test design | 30 overlapping 126-day windows, reward sees the return it is paid on | 27 non-overlapping folds, PPO retrained per fold | same |
| Unique out-of-sample days | 735 (counted as 3,780) | 3,401 | 3,401 |
| RL Sharpe | 1.47 | 1.07 | 1.19 |
| Equal-weight Sharpe | 1.24 | 1.15 | 1.42 |
| ΔSharpe (95 % CI) | +0.22 | −0.08 [−0.37, +0.18] | −0.23 [−0.57, +0.06] |
| p-value vs equal weight | 4×10⁻²² | 0.58 | 0.14 |
| Folds won by RL | 29 of 30 | 8 of 27 | 9 of 27 |

The leakage scanner (12 checks, oracle canary, positive control) passes on both markets. v1's headline is
retracted. *v1 figures: `backtesting/backtest_results.json` at commit `2d1dde3` (removed as invalid in `a6bf7d2`);
corrected figures: `runlog/phase0/artifacts/real/summary.json`.*

---

## 3. Phase 1 — data platform and backtester

* **Engine correctness.** The event-driven engine, a vectorised reference and the Phase 0 simulator agree to
  6.7×10⁻¹⁶ on daily returns.
* **Survivorship bias is large.** Holding today's index names over the whole history inflates equal-weight
  CAGR by **6.9 (A), 7.1 (B) and 6.5 (C) percentage points a year**; the Phase 0 US Sharpe of 1.42 becomes 0.88
  point-in-time.
* **Costs.** Equal weight pays 0.36–0.66 %/yr in costs; the high-turnover strategies later pay up to 2.2 %/yr
  (§5).
* **Classical baselines (2011 → 2026).** No configuration beat 1/N (SPA p = 0.53, 0.62, 0.69). PBO ranged from
  0.10 (A) to 0.89 (B): the in-sample winner's rank was unstable out of sample in the US.

---

## 4. Phase 2 — signals and risk models

**Forecasts are real but small.** Of 42 forecaster tests (7 models × 2 horizons × 3 universes), 17 passed the
CPCV rank-IC admission rule and 3 survived Holm correction (A 5-day LightGBM, A 5-day reversal, C 21-day
LightGBM). The best cross-sectional rank ICs:

| Universe | 5-day horizon | 21-day horizon |
|---|---|---|
| A India | LightGBM 0.030 | 12-1 momentum 0.038 |
| B US | IC-weighted ensemble 0.028 | IC-weighted ensemble 0.050 |
| C Global | reversal 0.022 | LightGBM 0.041 |

PatchTST never exceeded a rank IC of 0.01 and was never admitted. An IC of 0.03–0.05 explains well under 1 % of return variance, which turnover
costs of 1–2 %/yr can absorb (§5).

**Risk models.** Shrinkage beats the sample covariance everywhere (out-of-sample volatility of the
min-variance portfolio: A 13.2 % → 12.8 % with non-linear shrinkage, B 12.5 % → 12.1 %, C 10.7 % → 10.0 % with
Ledoit-Wolf). Co-kurtosis is stable across halves of a one-year window (split-half correlation 0.54–0.73);
co-skewness is not (−0.30 to +0.02), so skewness terms in P3 objectives are largely noise at that window.

---

## 5. Phase 3 — classical and RL allocators (RQ1, RQ2)

![Sharpe intervals](figures/sharpe_intervals.png)

**Research window, 2016-01 → 2025-11** (bold = best Sharpe in the universe):

| Strategy | A Sharpe | A vol | A MaxDD | B Sharpe | B vol | B MaxDD | C Sharpe | C vol | C MaxDD | Turnover (A/B/C, ×/yr) | Cost drag (A/B/C, %/yr) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| equal_weight | 0.85 | 19.0% | -43% | 0.94 | 20.8% | -34% | **0.98** | 15.5% | -37% | 2.2/1.7/1.9 | 0.67/0.38/0.57 |
| min_var | **0.99** | 14.7% | -29% | 0.69 | 15.0% | -27% | 0.89 | 11.8% | -29% | 3.8/4.7/4.8 | 1.10/0.92/1.20 |
| risk_parity | 0.89 | 17.1% | -38% | 0.90 | 18.4% | -33% | 0.96 | 14.0% | -36% | 2.3/2.2/2.3 | 0.68/0.45/0.62 |
| hrp | 0.93 | 16.1% | -35% | 0.83 | 17.2% | -32% | 0.93 | 13.3% | -34% | 3.2/3.6/3.6 | 0.91/0.69/0.91 |
| mvo_g5 | 0.73 | 15.7% | -34% | 0.73 | 19.9% | -33% | 0.58 | 15.8% | -36% | 4.6/4.6/5.8 | 1.31/1.09/1.66 |
| mvo_g20 | 0.86 | 14.9% | -30% | 0.73 | 16.0% | -29% | 0.78 | 13.0% | -33% | 3.6/4.4/4.8 | 1.07/0.93/1.29 |
| robust_mvo_g5_d1 | 0.87 | 16.5% | -36% | 0.82 | 18.4% | -32% | 0.90 | 14.3% | -36% | 2.8/2.8/3.1 | 0.82/0.59/0.80 |
| cvar_l2 | 0.86 | 19.2% | -41% | 0.93 | 21.5% | -34% | 0.92 | 16.9% | -37% | 5.0/4.7/7.6 | 1.39/1.06/2.24 |
| black_litterman_g5 | 0.87 | 15.4% | -37% | 0.78 | 17.5% | -34% | 0.75 | 13.5% | -33% | 1.4/1.7/1.4 | 0.43/0.41/0.41 |
| miqp_k10 | 0.80 | 16.0% | -34% | 0.73 | 20.1% | -34% | 0.55 | 16.1% | -34% | 5.4/5.1/6.0 | 1.52/1.22/1.80 |
| rl_allocator | 0.81 | 19.0% | -45% | **0.95** | 20.8% | -34% | 0.95 | 15.6% | -38% | 6.6/4.6/4.4 | 1.86/0.98/1.21 |
| rl_meta_allocator | 0.89 | 16.0% | -34% | 0.87 | 18.5% | -32% | 0.90 | 14.0% | -36% | 4.3/4.0/4.3 | 1.23/0.82/1.12 |

**Tests:**

| | A India | B US | C Global |
|---|---|---|---|
| SPA, all 11 vs 1/N (p) | 0.758 | 0.658 | 0.829 |
| Best signal-fed vs 1/N, monthly paired (p) | 0.326 (robust MVO) | 0.741 (CVaR) | 0.900 (CVaR) |
| RL vs MVO on the same signals (p) | 0.242 | 0.102 | 0.054 |
| Meta-allocator vs best convex (excess/month, p) | −0.01 %, 0.93 | −0.28 %, **0.016** (worse than 1/N) | −0.23 %, 0.056 |
| Deflated Sharpe of the best | 0.996 | 0.993 | 0.988 |
| PBO | 0.47 | 0.30 | 0.65 |

**Reading.**

* **RQ1: no.** The best signal-fed strategy never beats 1/N (p ≥ 0.33), and SPA, which accounts for having
  tried eleven, is far from significance everywhere. A high deflated Sharpe (0.988–0.996) only says the best Sharpe
  is unlikely to be zero, not that it beats 1/N.
* **RQ2: no.** RL beats plain MVO on the same signals by 0.34–0.53 %/month, but not significantly (p 0.05–0.24),
  and its daily returns correlate 0.989–0.998 with 1/N — the learned policy converges to near-equal weights.
  The meta-allocator did *worse* than 1/N in the US (p = 0.016, unadjusted).
* **Where the optimisers help is risk.** Min-variance cuts volatility by 23 % (A), 28 % (B) and 24 % (C) and
  drawdown by 13, 7 and 8 points; HRP and risk parity sit in between.
* **Turnover is the silent cost.** Signal-driven and RL strategies turn the book over 4–8 times a year and pay
  about 1–2 %/yr in costs, about the size of the edge a 0.03–0.05 IC could provide.

---

## 6. Phase 7 — the locked holdout (2025-12-01 → 2026-11-30)

![Equity curves](figures/equity_curves.png)

### 6.1 Pre-registered predictions

| | Prediction | Result |
|---|---|---|
| V1 | No strategy beats 1/N (SPA p ≥ 0.05 in every universe) | **Holds** — SPA p 0.924 (A), 0.122 (B), 0.764 (C) |
| V2 | Holdout Sharpe of 1/N and of the research-best strategy within the 5–95 % band of rolling one-year research Sharpes | **Does not hold** — India's min-variance −0.25 vs band floor −0.20; 1/N inside in all three |
| V3 | RL allocator vs 1/N daily correlation ≥ 0.95 | **Holds** — 0.995, 0.992, 0.993 |
| V4 | Learned router meets the Phase 5 targets on holdout-dated instances | **Holds** — 60 instances, median regret 0.000 %, 100 % within 1 %, 0 infeasible |
| V5 | Paper 1/N tracks the backtest engine (daily correlation ≥ 0.99) | **Holds** — 1.000 (A), 0.993 (B) |
| V6 | Decisions before the holdout identical with and without holdout data | **Holds** — maximum weight difference 0 |

### 6.2 Holdout performance

| Strategy | A Sharpe [95 % CI] | A ann. return | B Sharpe [95 % CI] | B ann. return | C Sharpe [95 % CI] | C ann. return |
|---|---|---|---|---|---|---|
| equal_weight | **0.28** [-1.6, 2.3] | +3.2% | 0.69 [-0.9, 2.7] | +10.3% | 0.60 [-1.3, 2.6] | +6.7% |
| min_var | -0.25 [-2.6, 2.3] | -4.2% | **1.36** [-0.4, 3.4] | +14.3% | -0.39 [-2.6, 1.8] | -3.9% |
| risk_parity | 0.10 [-1.9, 2.3] | +0.4% | 1.20 [-0.5, 3.2] | +13.5% | 0.34 [-1.8, 2.4] | +2.9% |
| hrp | 0.00 [-2.1, 2.3] | -0.9% | 1.32 [-0.4, 3.1] | +14.0% | 0.12 [-2.0, 2.3] | +0.7% |
| mvo_g5 | -0.84 [-3.0, 1.5] | -12.9% | 0.44 [-1.5, 2.8] | +5.8% | -0.22 [-2.3, 1.9] | -3.1% |
| mvo_g20 | -0.40 [-2.8, 2.2] | -6.1% | 0.88 [-1.1, 3.3] | +9.6% | -0.13 [-2.2, 1.9] | -1.7% |
| robust_mvo_g5_d1 | -0.00 [-2.0, 2.2] | -1.1% | 0.73 [-0.9, 2.7] | +8.6% | 0.26 [-1.8, 2.4] | +2.2% |
| cvar_l2 | 0.22 [-1.7, 2.3] | +2.2% | 0.39 [-1.2, 2.3] | +5.3% | 0.23 [-1.5, 2.0] | +2.2% |
| black_litterman_g5 | -0.41 [-2.7, 2.1] | -6.6% | 0.82 [-0.9, 3.0] | +9.7% | -0.49 [-2.6, 1.5] | -5.5% |
| miqp_k10 | -0.94 [-3.1, 1.4] | -14.4% | 0.46 [-1.6, 2.9] | +6.1% | -0.28 [-2.2, 1.7] | -3.8% |
| rl_allocator | 0.19 [-1.7, 2.2] | +1.7% | 0.95 [-0.7, 3.1] | +14.5% | **0.65** [-1.3, 2.6] | +7.2% |
| rl_meta_allocator | -0.15 [-2.3, 2.2] | -3.1% | 0.93 [-0.7, 3.0] | +11.9% | 0.30 [-1.7, 2.3] | +2.6% |

### 6.3 Analysis

![Research vs holdout](figures/research_vs_holdout.png)

* **1/N was the best strategy in India and second-best globally.** In the US, eight strategies had a higher
  point Sharpe, led by min-variance (1.36) and HRP (1.32), but the family-wise SPA p is 0.12.
* **One nominally significant result, which does not survive correction.** In the US the RL allocator
  beat 1/N by +0.31 %/month (Newey-West t = 3.0, unadjusted p = 0.012, 12 months). Across the 11 comparisons
  in that universe the Holm-adjusted p is 0.13; the same allocator trailed 1/N in India; and its daily returns
  correlate 0.992 with 1/N. It is reported, not claimed.
* **Research rankings did not carry over in A and B.** Spearman correlation between research and holdout
  Sharpe across the 12 strategies: +0.08 (A), −0.08 (B), +0.80 (C). In India every strategy that had beaten
  1/N in research lost to it in the holdout; in the US the reverse happened.
* **Why V2 failed.** India's min-variance, the research-best there (0.99), returned −4.2 % against +3.2 % for
  1/N; its holdout Sharpe (−0.25) fell just below the 5 % quantile of its rolling one-year research Sharpes
  (−0.20). One of four checked cells outside a 90 % band is consistent with chance, but the lesson is the
  pre-registered one: the research winner is not a safe bet for next year.
* **The promotion gate was vindicated.** In Phase 6 the gate evaluated India's min-variance (252-day window,
  20 % cap — the same configuration) on its 2012 → 2024-11 backtest: raw paired p = 0.028 and +39 % Sharpe
  uplift over 1/N. It archived the challenger because the Holm-adjusted p across the round was 0.14. An
  unadjusted gate would have promoted the strategy that then lost 4.2 % in the holdout year while 1/N made
  3.2 %.
* **Uncertainty.** A one-year Sharpe has a 95 % interval about four units wide (median 3.8–4.4 here); no
  holdout difference between strategies can be significant on its own. The holdout's value is as a check
  on the research conclusions, which it confirmed.
* **Integrity (V6).** Re-running the whole pipeline on data truncated at 2025-11-30 gave bit-identical
  pre-holdout weights for every convex strategy (and for MIQP, which is reported only), so no decision could
  have used holdout information.

### 6.4 Paper trading over the holdout

| | Paper | Backtest engine | Daily corr. | Tracking error | Rebalances with an alert |
|---|---|---|---|---|---|
| A | +2.85 % | +3.04 % | 1.000 | 0.19 % p.a. | 9 / 12 (DataDrift 8, PredictionDrift 6) |
| B | +13.77 % | +10.93 % | 0.993 | 1.86 % p.a. | 6 / 12 (DataDrift 4, PredictionDrift 4) |

The US gap of 2.8 points comes most likely from the two engines rebalancing on different 21-session grids
(paper from the holdout start, engine from the universe's first investable date). DataDrift fired at most
rebalances with no performance consequence and no PerformanceDrift alert: the PSI and IC thresholds need
recalibration on forward data.

---

## 7. Phase 4 — quantum benchmark (RQ3)

![Quantum gaps](figures/quantum_gaps.png)

36 instances from real global data (P1 cardinality, P2 integer lots, P3 mean–variance–skewness–kurtosis as a
degree-4 HUBO, P4 power-law impact as degree 3), 30 seeds each, 184 solver × instance cells, protocol
pre-registered. SCIP proved 24 of 36 optimal within 120 s.

| Hypothesis (pre-registered) | Result | Evidence |
|---|---|---|
| H1 no solver beats simulated annealing on P1/P2 | **Supported** | closest: tabu on P1, Holm p = 0.195 |
| H2 native HUBO no worse than quadratised | **Rejected as stated** | P3: native 36 % vs quadratised ≥ 1000 % (28 vs 414 variables); P4: native worse, 187 % vs 165 %, p = 0.031 |
| H3 classical post-processing closes most of every gap | **Supported** | median gap after post-processing 0.0 % for every solver, including random |
| H4 XY mixer more feasible than penalty QAOA on P1 | **Supported** | feasible-sample rate 1.00 vs 0.40, p = 8×10⁻¹² |

**Reading.** On the eight instances small enough for a simulator, CVaR-VQA had the lowest raw gaps, but SCIP
solves those instances exactly in ≤ 4 s, and post-processing erases the difference. At sizes where SCIP times
out, only classical heuristics compete, and none is uniformly best — which motivated the router. Circuit
resources rule out near-term hardware for P3 (depth 25,471 and 12,316 two-qubit gates at 16 qubits). Full
write-up: [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md).

---

## 8. Phase 5 — solver router (RQ4)

![Router cost](figures/router_cost.png)

The selector (quantile gradient-boosting models of each solver's gap and time, 15 problem features) was
trained on 240 instances dated 2011–2018 and tested on 120 held-out instances dated 2019–2025, then re-tested
on 60 instances built on holdout month-ends.

| Policy | Median regret | Within 1 % | Infeasible | Mean CPU, Phase 5 | Mean CPU, holdout |
|---|---|---|---|---|---|
| learned router | 0.000 % | 100 % | 0 | 0.45 s | 0.39 s |
| race all solvers | 0.000 % | 100 % | 0 | 9.34 s | 7.62 s |
| single best (tabu) | 0.000 % | 100 % | 0 | 0.64 s | 0.60 s |
| safety net only | 0.000 % | 100 % | 0 | 0.012 s | 0.008 s |

**RQ4: yes, with a caveat.** The learned router matches racing every solver at about 5 % of the CPU and never
returns an infeasible portfolio. On these instances the classical safety net alone achieves the same, so the
router's value is cost control, provenance and robustness rather than better solutions.

---

## 9. Phase 6 — production (RQ5)

![API latency](figures/api_latency.png)

| Check | Result |
|---|---|
| Load test (open-loop Poisson, 40 req/s, 60 s) | 2,586 requests, 0 errors; optimise p50 12 ms, p99 71 ms (SLO 60 / 250 ms); job status p99 12 ms (SLO 50 ms) |
| Alert drills | 7/7 alerts fire under their fault and resolve after it (latency, error rate, solver fallback, budget, data / prediction / performance drift) |
| Promotion drill | forced challenger promoted only after 2 shadow and 2 canary cycles; a second one rolled back automatically on an alert during its canary; audit chains verify |
| Statistical gate | 10/10 challengers archived (India raw p 0.03–0.11, Holm 0.14; US p ≥ 0.63) |
| Paper replay before the holdout | A +8.1 % vs engine +9.9 % (corr. 0.995); B +19.0 % vs +18.6 % (corr. 0.999) |

**RQ5: yes, within scope** — a single-host stack with simulated brokers and time-compressed replay; forward
paper trading started on 2026-12-01.

---

## 10. Discussion

**Why equal weight wins.** The signals carry information (rank IC 0.03–0.05), but optimisers turn small,
noisy expected-return differences into concentrated, high-turnover portfolios. Estimation error in the inputs
and 1–2 %/yr of trading costs consume the edge. Equal weight has no estimation error and among the lowest turnover
of the twelve rules (only Black-Litterman trades less). This is the DeMiguel–Garlappi–Uppal result reproduced with modern methods, real costs
and three markets.

**What does work.** Risk-based allocation (min-variance, HRP, risk parity) reliably lowers volatility and
drawdown; whether that is worth a lower Sharpe in some markets is a preference, not a statistical finding.
Shrinkage covariance helps everywhere.

**What the process bought.** The v1 audit, the leakage suite, the locked holdout and pre-registration turned a
headline that would not have survived scrutiny into a set of results that do — mostly negative, all checkable.
The promotion gate's multiple-testing control kept out one challenger that then failed in the holdout.

## 11. Threats to validity

* **Short holdout.** One year; confidence intervals on Sharpe are about ±2. The holdout confirms the research
  conclusions; it cannot establish new ones.
* **Data.** Yahoo Finance prices are revised; corporate actions and delistings are handled best-effort;
  candidate pools are built from today's knowledge of past members (survivorship reduced, not eliminated).
* **Pre-lock exposure.** Phase 1 baselines and Phase 2 signal admission ran on data that included the later
  holdout dates (disclosed in `config/holdout.json`); no Phase 3 parameter was selected on them.
* **Costs.** The impact model is calibrated from public liquidity data, not from own fills.
* **Quantum.** Noiseless simulators only, ≤ 16 qubits; no hardware runs; penalty weights tuned with SA.
* **RL reproducibility.** PyTorch training is not bit-identical across CPUs; RL results vary slightly by machine.
* **Production.** Single-host queue and registry; load measured on a shared CI runner.

## 12. Reproducing these results

```powershell
.\tasks.ps1 install
.\tasks.ps1 data; .\tasks.ps1 curate; .\tasks.ps1 features
.\tasks.ps1 phase3-report       # research window
.\tasks.ps1 phase4-report       # quantum benchmark (hours; --quick ~5 min)
.\tasks.ps1 phase5-report       # router
.\tasks.ps1 phase6-report       # production checks
.\tasks.ps1 phase7-report       # holdout validation (labelled reproduction)
.\tasks.ps1 figures             # figures in docs/figures from the committed artifacts
```

The GitHub workflows `phaseN-real-data.yml` and `phase7-validation.yml` produced the committed artifacts; each
artifact directory includes the data manifest (per-file SHA-256) and the run's logs.
