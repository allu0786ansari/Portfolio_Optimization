# Phase 1 report - data platform, event-driven backtester, overfitting statistics

Source: **curated** - execution: next-session **open**, orders sized at decision, costs = commission + half-spread + k*sigma*sqrt(Q/ADV) - rebalance every 21 sessions - generated 2026-12-01T12:29:41+00:00.

## Exit gate

* Engine validation (1/N and min-variance; event vs reference vs Phase 0 simulator, |diff| <= 1e-09 on A, B): **PASS** (max |diff| 6.7e-16)

## A - nifty (INR, NSE)

77/77 pool names loaded, 4170 calendar rows 2010-01-04 -> 2026-12-01; K = 30, eligible per day median 30, 71 names ever eligible. Evaluation 2011-02-01 -> 2026-12-01 (186 decisions).

Engine validation: max |diff| 6.7e-16 (pass).

| Strategy | Sharpe | 95% CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost drag/yr |
|---|---|---|---|---|---|---|---|---|
| markowitz_v1 | 1.05 | [0.59, 1.56] | 1.00 | 15.3% | 14.6% | -29.3% | 4.60 | 1.3% |
| min_var_252_cap20 | 1.01 | [0.55, 1.51] | 1.00 | 14.2% | 14.2% | -29.4% | 3.95 | 1.1% |
| min_var_252_cap10 | 0.96 | [0.49, 1.47] | 1.00 | 13.4% | 14.2% | -30.9% | 3.45 | 1.0% |
| min_var_126_cap20 | 0.95 | [0.49, 1.45] | 1.00 | 13.4% | 14.3% | -30.3% | 5.17 | 1.5% |
| min_var_126_cap10 | 0.90 | [0.41, 1.40] | 1.00 | 12.6% | 14.3% | -31.3% | 4.41 | 1.2% |
| min_var_63_cap20 | 0.89 | [0.43, 1.40] | 1.00 | 12.7% | 14.6% | -30.5% | 7.42 | 2.0% |
| min_var_63_cap10 | 0.88 | [0.38, 1.40] | 1.00 | 12.4% | 14.5% | -31.5% | 6.33 | 1.7% |
| inverse_vol_252 | 0.82 | [0.29, 1.34] | 1.00 | 13.5% | 17.3% | -38.8% | 2.13 | 0.6% |
| inverse_vol_63 | 0.81 | [0.26, 1.34] | 1.00 | 13.2% | 17.2% | -39.1% | 2.61 | 0.7% |
| equal_weight | 0.77 | [0.25, 1.28] | 1.00 | 13.4% | 18.5% | -42.6% | 2.18 | 0.7% |
| *benchmark, total return* | 0.79 | | | 11.4% | 15.1% | -36.3% | | |
| *price index (no dividends)* | 0.69 | | | 10.5% | 16.4% | -38.4% | | |

Benchmark: nifty: NIFTYBEES.NS (total-return ETF proxy) from 2010-01-05; ^NSEI before.

Cost sensitivity (net Sharpe):

| Strategy | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| equal_weight | 0.81 | 0.79 | 0.77 | 0.74 |
| inverse_vol_63 | 0.85 | 0.83 | 0.81 | 0.77 |
| min_var_252_cap20 | 1.09 | 1.05 | 1.01 | 0.92 |
| markowitz_v1 | 1.14 | 1.09 | 1.05 | 0.96 |
| inverse_vol_252 | 0.85 | 0.84 | 0.82 | 0.78 |
| min_var_63_cap10 | 1.00 | 0.94 | 0.88 | 0.76 |
| min_var_63_cap20 | 1.03 | 0.96 | 0.89 | 0.75 |
| min_var_126_cap10 | 0.99 | 0.94 | 0.90 | 0.81 |
| min_var_126_cap20 | 1.05 | 1.00 | 0.95 | 0.85 |
| min_var_252_cap10 | 1.03 | 0.99 | 0.96 | 0.89 |

Survivorship (point-in-time universe vs today's top-K held throughout):

| Strategy | PIT Sharpe | Static Sharpe | PIT CAGR | Static CAGR | CAGR inflation |
|---|---|---|---|---|---|
| equal_weight | 0.77 | 1.12 | 13.4% | 20.3% | 6.9% |
| min_var_252_cap20 | 1.01 | 1.29 | 14.2% | 19.4% | 5.2% |

Overfitting statistics over 10 configurations:

* Best in-sample: **markowitz_v1**; deflated Sharpe ratio **1.00** (SR0 = 0.14 annualised)
* PBO (CSCV, 4000 combinations): **0.10**; P(OOS loss of IS winner) 0.00
* Hansen SPA vs equal weight: p = **0.526** (small p = some configuration genuinely beats 1/N)
* Hansen SPA vs the total-return benchmark: p = **0.097**
* CPCV (9 paths) of 'pick the in-sample best': Sharpe mean 1.05, range [1.05, 1.05]; chosen {'markowitz_v1': 45}

## B - sp500 (USD, NYSE)

75/75 pool names loaded, 4253 calendar rows 2010-01-04 -> 2026-11-30; K = 30, eligible per day median 30, 66 names ever eligible. Evaluation 2011-01-03 -> 2026-11-30 (191 decisions).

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

152/152 pool names loaded, 4381 calendar rows 2010-01-04 -> 2026-11-30; K = 60, eligible per day median 60, 137 names ever eligible. Evaluation 2011-01-03 -> 2026-11-30 (197 decisions).

Engine validation: max |diff| 7.2e-03 (informational).

| Strategy | Sharpe | 95% CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost drag/yr |
|---|---|---|---|---|---|---|---|---|
| markowitz_v1 | 0.92 | [0.38, 1.49] | 1.00 | 10.5% | 11.5% | -29.0% | 5.24 | 1.3% |
| equal_weight | 0.85 | [0.28, 1.45] | 1.00 | 12.3% | 15.0% | -37.1% | 2.01 | 0.6% |
| inverse_vol_252 | 0.85 | [0.28, 1.46] | 1.00 | 11.5% | 14.0% | -36.2% | 2.05 | 0.5% |
| inverse_vol_63 | 0.85 | [0.30, 1.46] | 1.00 | 11.3% | 13.8% | -36.7% | 2.63 | 0.7% |
| min_var_126_cap10 | 0.81 | [0.26, 1.39] | 1.00 | 9.1% | 11.6% | -30.3% | 5.97 | 1.5% |
| min_var_126_cap20 | 0.81 | [0.27, 1.40] | 1.00 | 9.0% | 11.5% | -30.2% | 6.19 | 1.5% |
| min_var_252_cap20 | 0.80 | [0.27, 1.37] | 1.00 | 8.7% | 11.2% | -29.0% | 4.78 | 1.2% |
| min_var_252_cap10 | 0.79 | [0.27, 1.36] | 1.00 | 8.7% | 11.4% | -29.3% | 4.61 | 1.1% |
| min_var_63_cap10 | 0.77 | [0.23, 1.35] | 1.00 | 8.7% | 11.7% | -30.6% | 8.16 | 2.0% |
| min_var_63_cap20 | 0.76 | [0.22, 1.34] | 1.00 | 8.5% | 11.7% | -30.6% | 8.40 | 2.1% |
| *benchmark, total return* | 0.78 | | | 9.8% | 13.0% | -36.0% | | |
| *price index (no dividends)* | 0.67 | | | 8.6% | 13.6% | -37.2% | | |

Benchmark: nifty: NIFTYBEES.NS (total-return ETF proxy) from 2010-01-05; ^NSEI before; sp500: SPY (total-return ETF proxy) from 2010-01-05; ^GSPC before.

Cost sensitivity (net Sharpe):

| Strategy | 0x | 0.5x | 1x | 2x |
|---|---|---|---|---|
| equal_weight | 0.89 | 0.87 | 0.85 | 0.81 |
| inverse_vol_63 | 0.89 | 0.87 | 0.85 | 0.80 |
| min_var_252_cap20 | 0.90 | 0.85 | 0.80 | 0.70 |
| markowitz_v1 | 1.04 | 0.98 | 0.92 | 0.81 |
| inverse_vol_252 | 0.89 | 0.87 | 0.85 | 0.81 |
| min_var_63_cap10 | 0.95 | 0.86 | 0.77 | 0.60 |
| min_var_63_cap20 | 0.94 | 0.85 | 0.76 | 0.58 |
| min_var_126_cap10 | 0.94 | 0.87 | 0.81 | 0.68 |
| min_var_126_cap20 | 0.94 | 0.87 | 0.81 | 0.67 |
| min_var_252_cap10 | 0.89 | 0.84 | 0.79 | 0.69 |

Survivorship (point-in-time universe vs today's top-K held throughout):

| Strategy | PIT Sharpe | Static Sharpe | PIT CAGR | Static CAGR | CAGR inflation |
|---|---|---|---|---|---|
| equal_weight | 0.85 | 1.23 | 12.3% | 18.8% | 6.5% |
| min_var_252_cap20 | 0.80 | 1.21 | 8.7% | 14.3% | 5.5% |

Overfitting statistics over 10 configurations:

* Best in-sample: **markowitz_v1**; deflated Sharpe ratio **1.00** (SR0 = 0.08 annualised)
* PBO (CSCV, 4000 combinations): **0.41**; P(OOS loss of IS winner) 0.00
* Hansen SPA vs equal weight: p = **0.689** (small p = some configuration genuinely beats 1/N)
* Hansen SPA vs the total-return benchmark: p = **0.022**
* CPCV (9 paths) of 'pick the in-sample best': Sharpe mean 0.81, range [0.63, 0.92]; chosen {'markowitz_v1': 37, 'equal_weight': 7, 'inverse_vol_63': 1}

## Reading this report

* Every number is out of sample in the sense that each decision uses data up to its decision instant only; there is no fitted model in Phase 1 - the 'training' is the choice among configurations, which PBO / DSR / SPA / CPCV account for.
* Universe C trades each leg on its own exchange; NSE prices are converted at the last USD/INR fix published before the decision.
* Data limitations are listed in each `data/curated/<name>/card.json`.
