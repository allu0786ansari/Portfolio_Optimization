# Phase 1 report - data platform, event-driven backtester, overfitting statistics

Source: **curated** - execution: next-session **open**, orders sized at decision, costs = commission + half-spread + k*sigma*sqrt(Q/ADV) - rebalance every 21 sessions - generated 2026-12-01T11:46:51+00:00.

## Exit gate

* Engine validation (1/N and min-variance; event vs reference vs Phase 0 simulator, |diff| <= 1e-09 on A, B): **PASS** (max |diff| 6.7e-16)

## A - nifty (INR, NSE)

74/77 pool names loaded, 4170 calendar rows 2010-01-04 -> 2026-12-01; K = 30, eligible per day median 30, 70 names ever eligible. Evaluation 2011-02-01 -> 2026-12-01 (186 decisions).

Engine validation: max |diff| 6.7e-16 (pass).

| Strategy | Sharpe | 95% CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost drag/yr |
|---|---|---|---|---|---|---|---|---|
| markowitz_v1 | 1.06 | [0.59, 1.56] | 1.00 | 15.3% | 14.5% | -27.7% | 4.47 | 1.3% |
| min_var_252_cap20 | 1.02 | [0.57, 1.51] | 1.00 | 14.3% | 14.1% | -27.7% | 3.81 | 1.1% |
| min_var_252_cap10 | 0.98 | [0.50, 1.47] | 1.00 | 13.6% | 14.1% | -29.8% | 3.37 | 1.0% |
| min_var_126_cap20 | 0.97 | [0.52, 1.47] | 1.00 | 13.7% | 14.2% | -28.8% | 5.01 | 1.4% |
| min_var_126_cap10 | 0.93 | [0.47, 1.42] | 1.00 | 13.0% | 14.2% | -30.2% | 4.35 | 1.2% |
| min_var_63_cap20 | 0.92 | [0.46, 1.41] | 1.00 | 12.9% | 14.4% | -29.1% | 7.23 | 2.0% |
| min_var_63_cap10 | 0.91 | [0.42, 1.43] | 1.00 | 12.8% | 14.4% | -30.3% | 6.25 | 1.7% |
| inverse_vol_252 | 0.83 | [0.30, 1.33] | 1.00 | 13.6% | 17.1% | -37.9% | 2.10 | 0.6% |
| inverse_vol_63 | 0.82 | [0.28, 1.33] | 1.00 | 13.3% | 17.0% | -38.2% | 2.57 | 0.7% |
| equal_weight | 0.78 | [0.27, 1.29] | 1.00 | 13.5% | 18.2% | -39.6% | 2.16 | 0.7% |
| *benchmark, total return* | 0.79 | | | 11.4% | 15.1% | -36.3% | | |
| *price index (no dividends)* | 0.69 | | | 10.5% | 16.4% | -38.4% | | |

Benchmark: nifty: NIFTYBEES.NS (total-return ETF proxy) from 2010-01-05; ^NSEI before.

Cost sensitivity (net Sharpe):

| Strategy | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| equal_weight | 0.82 | 0.80 | 0.78 | 0.75 |
| inverse_vol_63 | 0.86 | 0.84 | 0.82 | 0.78 |
| min_var_252_cap20 | 1.10 | 1.06 | 1.02 | 0.94 |
| markowitz_v1 | 1.15 | 1.10 | 1.06 | 0.97 |
| inverse_vol_252 | 0.87 | 0.85 | 0.83 | 0.80 |
| min_var_63_cap10 | 1.03 | 0.97 | 0.91 | 0.79 |
| min_var_63_cap20 | 1.06 | 0.99 | 0.92 | 0.78 |
| min_var_126_cap10 | 1.02 | 0.98 | 0.93 | 0.85 |
| min_var_126_cap20 | 1.07 | 1.02 | 0.97 | 0.87 |
| min_var_252_cap10 | 1.05 | 1.01 | 0.98 | 0.91 |

Survivorship (point-in-time universe vs today's top-K held throughout):

| Strategy | PIT Sharpe | Static Sharpe | PIT CAGR | Static CAGR | CAGR inflation |
|---|---|---|---|---|---|
| equal_weight | 0.78 | 1.12 | 13.5% | 20.3% | 6.8% |
| min_var_252_cap20 | 1.02 | 1.29 | 14.3% | 19.4% | 5.0% |

Overfitting statistics over 10 configurations:

* Best in-sample: **markowitz_v1**; deflated Sharpe ratio **1.00** (SR0 = 0.14 annualised)
* PBO (CSCV, 4000 combinations): **0.11**; P(OOS loss of IS winner) 0.00
* Hansen SPA vs equal weight: p = **0.530** (small p = some configuration genuinely beats 1/N)
* Hansen SPA vs the total-return benchmark: p = **0.076**
* CPCV (9 paths) of 'pick the in-sample best': Sharpe mean 1.06, range [1.06, 1.06]; chosen {'markowitz_v1': 45}

## B - sp500 (USD, NYSE)

75/76 pool names loaded, 4253 calendar rows 2010-01-04 -> 2026-11-30; K = 30, eligible per day median 30, 66 names ever eligible. Evaluation 2011-01-03 -> 2026-11-30 (191 decisions).

Engine validation: max |diff| 6.7e-16 (pass).

| Strategy | Sharpe | 95% CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost drag/yr |
|---|---|---|---|---|---|---|---|---|
| min_var_126_cap20 | 0.90 | [0.48, 1.39] | 1.00 | 12.2% | 13.8% | -25.1% | 5.42 | 1.0% |
| min_var_126_cap10 | 0.90 | [0.46, 1.36] | 1.00 | 12.7% | 14.5% | -26.8% | 4.55 | 0.9% |
| equal_weight | 0.88 | [0.44, 1.33] | 1.00 | 16.4% | 19.4% | -34.1% | 1.74 | 0.4% |
| min_var_63_cap10 | 0.88 | [0.43, 1.36] | 1.00 | 12.6% | 14.7% | -27.3% | 6.06 | 1.1% |
| min_var_63_cap20 | 0.86 | [0.41, 1.35] | 1.00 | 11.8% | 14.1% | -27.1% | 7.26 | 1.3% |
| inverse_vol_63 | 0.86 | [0.41, 1.29] | 1.00 | 14.5% | 17.6% | -32.7% | 2.38 | 0.5% |
| markowitz_v1 | 0.86 | [0.39, 1.40] | 1.00 | 11.8% | 14.2% | -26.9% | 5.42 | 1.0% |
| inverse_vol_252 | 0.85 | [0.41, 1.28] | 1.00 | 14.4% | 17.7% | -33.2% | 1.90 | 0.4% |
| min_var_252_cap10 | 0.81 | [0.36, 1.30] | 1.00 | 11.4% | 14.6% | -29.3% | 3.71 | 0.7% |
| min_var_252_cap20 | 0.79 | [0.36, 1.29] | 1.00 | 10.5% | 13.9% | -27.4% | 4.40 | 0.8% |
| *benchmark, total return* | 0.84 | | | 13.7% | 17.1% | -33.7% | | |
| *price index (no dividends)* | 0.73 | | | 11.8% | 17.2% | -33.9% | | |

Benchmark: sp500: SPY (total-return ETF proxy) from 2010-01-05; ^GSPC before.

Cost sensitivity (net Sharpe):

| Strategy | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| equal_weight | 0.90 | 0.89 | 0.88 | 0.86 |
| inverse_vol_63 | 0.88 | 0.87 | 0.86 | 0.83 |
| min_var_252_cap20 | 0.85 | 0.82 | 0.79 | 0.73 |
| markowitz_v1 | 0.92 | 0.89 | 0.86 | 0.79 |
| inverse_vol_252 | 0.87 | 0.86 | 0.85 | 0.83 |
| min_var_63_cap10 | 0.95 | 0.92 | 0.88 | 0.81 |
| min_var_63_cap20 | 0.95 | 0.91 | 0.86 | 0.77 |
| min_var_126_cap10 | 0.95 | 0.93 | 0.90 | 0.84 |
| min_var_126_cap20 | 0.97 | 0.94 | 0.90 | 0.83 |
| min_var_252_cap10 | 0.86 | 0.84 | 0.81 | 0.76 |

Survivorship (point-in-time universe vs today's top-K held throughout):

| Strategy | PIT Sharpe | Static Sharpe | PIT CAGR | Static CAGR | CAGR inflation |
|---|---|---|---|---|---|
| equal_weight | 0.88 | 1.18 | 16.4% | 23.5% | 7.1% |
| min_var_252_cap20 | 0.79 | 1.16 | 10.5% | 16.7% | 6.2% |

Overfitting statistics over 10 configurations:

* Best in-sample: **min_var_126_cap20**; deflated Sharpe ratio **1.00** (SR0 = 0.06 annualised)
* PBO (CSCV, 4000 combinations): **0.89**; P(OOS loss of IS winner) 0.00
* Hansen SPA vs equal weight: p = **0.622** (small p = some configuration genuinely beats 1/N)
* Hansen SPA vs the total-return benchmark: p = **0.052**
* CPCV (9 paths) of 'pick the in-sample best': Sharpe mean 0.74, range [0.67, 0.89]; chosen {'min_var_126_cap20': 21, 'equal_weight': 11, 'min_var_126_cap10': 6, 'min_var_63_cap10': 4, 'markowitz_v1': 3}

## C - global (USD, NSE, NYSE)

149/153 pool names loaded, 4381 calendar rows 2010-01-04 -> 2026-11-30; K = 60, eligible per day median 60, 136 names ever eligible. Evaluation 2011-01-03 -> 2026-11-30 (197 decisions).

Engine validation: max |diff| 7.6e-03 (informational).

| Strategy | Sharpe | 95% CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost drag/yr |
|---|---|---|---|---|---|---|---|---|
| markowitz_v1 | 0.92 | [0.40, 1.48] | 1.00 | 10.4% | 11.5% | -28.3% | 5.21 | 1.3% |
| equal_weight | 0.86 | [0.30, 1.45] | 1.00 | 12.4% | 14.9% | -36.5% | 2.00 | 0.6% |
| inverse_vol_252 | 0.85 | [0.28, 1.47] | 1.00 | 11.5% | 13.9% | -35.8% | 2.04 | 0.5% |
| inverse_vol_63 | 0.85 | [0.30, 1.47] | 1.00 | 11.3% | 13.7% | -36.3% | 2.61 | 0.6% |
| min_var_126_cap10 | 0.82 | [0.27, 1.40] | 1.00 | 9.2% | 11.5% | -29.5% | 5.96 | 1.5% |
| min_var_126_cap20 | 0.82 | [0.28, 1.41] | 1.00 | 9.1% | 11.4% | -29.4% | 6.16 | 1.5% |
| min_var_252_cap20 | 0.80 | [0.28, 1.37] | 1.00 | 8.7% | 11.2% | -28.4% | 4.72 | 1.1% |
| min_var_252_cap10 | 0.80 | [0.27, 1.36] | 1.00 | 8.7% | 11.3% | -28.7% | 4.56 | 1.1% |
| min_var_63_cap10 | 0.78 | [0.23, 1.37] | 1.00 | 8.8% | 11.7% | -30.1% | 8.13 | 2.0% |
| min_var_63_cap20 | 0.77 | [0.23, 1.35] | 1.00 | 8.6% | 11.6% | -30.1% | 8.35 | 2.0% |
| *benchmark, total return* | 0.78 | | | 9.8% | 13.0% | -36.0% | | |
| *price index (no dividends)* | 0.67 | | | 8.6% | 13.6% | -37.2% | | |

Benchmark: nifty: NIFTYBEES.NS (total-return ETF proxy) from 2010-01-05; ^NSEI before; sp500: SPY (total-return ETF proxy) from 2010-01-05; ^GSPC before.

Cost sensitivity (net Sharpe):

| Strategy | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| equal_weight | 0.90 | 0.88 | 0.86 | 0.82 |
| inverse_vol_63 | 0.90 | 0.88 | 0.85 | 0.80 |
| min_var_252_cap20 | 0.91 | 0.85 | 0.80 | 0.70 |
| markowitz_v1 | 1.04 | 0.98 | 0.92 | 0.81 |
| inverse_vol_252 | 0.89 | 0.87 | 0.85 | 0.82 |
| min_var_63_cap10 | 0.95 | 0.87 | 0.78 | 0.61 |
| min_var_63_cap20 | 0.94 | 0.86 | 0.77 | 0.59 |
| min_var_126_cap10 | 0.95 | 0.89 | 0.82 | 0.70 |
| min_var_126_cap20 | 0.95 | 0.88 | 0.82 | 0.69 |
| min_var_252_cap10 | 0.90 | 0.85 | 0.80 | 0.69 |

Survivorship (point-in-time universe vs today's top-K held throughout):

| Strategy | PIT Sharpe | Static Sharpe | PIT CAGR | Static CAGR | CAGR inflation |
|---|---|---|---|---|---|
| equal_weight | 0.86 | 1.23 | 12.4% | 18.8% | 6.4% |
| min_var_252_cap20 | 0.80 | 1.21 | 8.7% | 14.3% | 5.6% |

Overfitting statistics over 10 configurations:

* Best in-sample: **markowitz_v1**; deflated Sharpe ratio **1.00** (SR0 = 0.07 annualised)
* PBO (CSCV, 4000 combinations): **0.46**; P(OOS loss of IS winner) 0.00
* Hansen SPA vs equal weight: p = **0.696** (small p = some configuration genuinely beats 1/N)
* Hansen SPA vs the total-return benchmark: p = **0.018**
* CPCV (9 paths) of 'pick the in-sample best': Sharpe mean 0.79, range [0.59, 0.92]; chosen {'markowitz_v1': 35, 'equal_weight': 9, 'min_var_126_cap10': 1}

## Reading this report

* Every number is out of sample in the sense that each decision uses data up to its decision instant only; there is no fitted model in Phase 1 - the 'training' is the choice among configurations, which PBO / DSR / SPA / CPCV account for.
* Universe C trades each leg on its own exchange; NSE prices are converted at the last USD/INR fix published before the decision.
* Data limitations are listed in each `data/curated/<name>/card.json`.
