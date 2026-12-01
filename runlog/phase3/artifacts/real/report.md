# Phase 3 report - classical optimisers and redesigned RL

Source: **curated**; evaluation 2016-01-01 -> research end (holdout from **2025-12-01** locked); event engine (next open, commission + spread + impact); generated 2026-12-01T20:14:26+00:00.

## Exit gate

* Strategy CPCV report with DSR and PBO for every universe, holdout untouched: **PASS** (A: DSR+PBO ok, holdout untouched, B: DSR+PBO ok, holdout untouched, C: DSR+PBO ok, holdout untouched).

## A - nifty

Evaluation 2016-01-01 -> 2025-11-28; walk-forward signals from 2013-01-01.

Walk-forward (deployment) rank IC of the 21-day signals:

| Signal | Rank IC | 95 % CI |
|---|---|---|
| ridge | 0.0179 | [-0.0206, 0.0542] |
| lightgbm | 0.0196 | [-0.0063, 0.0459] |
| momentum_12_1 | 0.0354 | [-0.0090, 0.0727] |
| ensemble | 0.0311 | [-0.0072, 0.0668] |

| Strategy | Sharpe | 95 % CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost/yr |
|---|---|---|---|---|---|---|---|---|
| min_var | 0.99 | [0.37, 1.59] | 1.00 | 14.3% | 14.7% | -29.4% | 3.80 | 1.1% |
| hrp | 0.93 | [0.25, 1.60] | 1.00 | 14.6% | 16.1% | -35.2% | 3.25 | 0.9% |
| rl_meta_allocator | 0.89 | [0.23, 1.55] | 1.00 | 13.9% | 16.0% | -34.1% | 4.30 | 1.2% |
| risk_parity | 0.89 | [0.20, 1.54] | 1.00 | 14.6% | 17.1% | -37.5% | 2.33 | 0.7% |
| robust_mvo_g5_d1 | 0.87 | [0.19, 1.55] | 1.00 | 14.0% | 16.5% | -35.6% | 2.83 | 0.8% |
| black_litterman_g5 | 0.87 | [0.22, 1.50] | 1.00 | 13.0% | 15.4% | -37.3% | 1.43 | 0.4% |
| cvar_l2 | 0.86 | [0.18, 1.53] | 1.00 | 15.8% | 19.2% | -41.4% | 4.96 | 1.4% |
| mvo_g20 | 0.86 | [0.26, 1.48] | 1.00 | 12.4% | 14.9% | -29.6% | 3.64 | 1.1% |
| equal_weight | 0.85 | [0.16, 1.54] | 0.99 | 15.4% | 19.0% | -42.6% | 2.24 | 0.7% |
| rl_allocator | 0.81 | [0.09, 1.50] | 0.99 | 14.5% | 19.0% | -45.2% | 6.61 | 1.9% |
| miqp_k10 | 0.80 | [0.19, 1.45] | 0.99 | 12.1% | 16.0% | -33.7% | 5.41 | 1.5% |
| mvo_g5 | 0.73 | [0.14, 1.37] | 0.99 | 10.7% | 15.7% | -33.9% | 4.62 | 1.3% |

* Best in sample: **min_var**; deflated Sharpe **1.00**; PBO **0.47**; SPA vs 1/N p = **0.758**; CPCV 'pick the best' mean path Sharpe 0.92 [0.70, 0.99].
* **RQ1** (signals + optimiser vs 1/N / min-variance): robust_mvo_g5_d1 0.87 vs equal_weight 0.85: mean monthly difference -0.1%, Newey-West t -0.99, p 0.326; robust_mvo_g5_d1 0.87 vs min_var 0.99: mean monthly difference -0.0%, Newey-West t -0.00, p 0.996; SPA of all signal-fed optimisers vs 1/N p = 0.640.
* **RQ2** (RL vs convex): rl_allocator 0.81 vs mvo_g5 0.73: mean monthly difference 0.3%, Newey-West t 1.17, p 0.242; rl_meta_allocator 0.89 vs min_var 0.99: mean monthly difference -0.0%, Newey-West t -0.09, p 0.932.
* Solvers: MIQP status {'optimal': 174}; fallbacks none.

## B - sp500

Evaluation 2016-01-04 -> 2025-11-28; walk-forward signals from 2012-01-01.

Walk-forward (deployment) rank IC of the 21-day signals:

| Signal | Rank IC | 95 % CI |
|---|---|---|
| ridge | 0.0406 | [0.0054, 0.0757] |
| lightgbm | 0.0154 | [-0.0140, 0.0449] |
| momentum_12_1 | 0.0258 | [-0.0108, 0.0574] |
| ensemble | 0.0331 | [0.0016, 0.0636] |

| Strategy | Sharpe | 95 % CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost/yr |
|---|---|---|---|---|---|---|---|---|
| rl_allocator | 0.95 | [0.36, 1.55] | 1.00 | 19.2% | 20.8% | -34.0% | 4.59 | 1.0% |
| equal_weight | 0.94 | [0.32, 1.53] | 1.00 | 19.0% | 20.8% | -34.1% | 1.71 | 0.4% |
| cvar_l2 | 0.93 | [0.33, 1.52] | 1.00 | 19.3% | 21.5% | -33.8% | 4.66 | 1.1% |
| risk_parity | 0.90 | [0.29, 1.54] | 1.00 | 16.1% | 18.4% | -32.9% | 2.17 | 0.4% |
| rl_meta_allocator | 0.87 | [0.27, 1.47] | 1.00 | 15.6% | 18.5% | -31.8% | 4.02 | 0.8% |
| hrp | 0.83 | [0.22, 1.47] | 0.99 | 13.6% | 17.2% | -31.8% | 3.55 | 0.7% |
| robust_mvo_g5_d1 | 0.82 | [0.21, 1.40] | 0.99 | 14.4% | 18.4% | -32.0% | 2.82 | 0.6% |
| black_litterman_g5 | 0.78 | [0.21, 1.37] | 0.99 | 12.9% | 17.5% | -33.8% | 1.66 | 0.4% |
| mvo_g20 | 0.73 | [0.14, 1.33] | 0.99 | 11.1% | 16.0% | -29.2% | 4.41 | 0.9% |
| miqp_k10 | 0.73 | [0.18, 1.29] | 0.99 | 13.4% | 20.1% | -34.1% | 5.06 | 1.2% |
| mvo_g5 | 0.73 | [0.17, 1.29] | 0.99 | 13.3% | 19.9% | -33.3% | 4.57 | 1.1% |
| min_var | 0.69 | [0.11, 1.31] | 0.98 | 9.7% | 15.0% | -27.4% | 4.67 | 0.9% |

* Best in sample: **rl_allocator**; deflated Sharpe **0.99**; PBO **0.30**; SPA vs 1/N p = **0.658**; CPCV 'pick the best' mean path Sharpe 0.91 [0.85, 0.94].
* **RQ1** (signals + optimiser vs 1/N / min-variance): cvar_l2 0.93 vs equal_weight 0.94: mean monthly difference 0.0%, Newey-West t 0.33, p 0.741; cvar_l2 0.93 vs min_var 0.69: mean monthly difference 0.8%, Newey-West t 2.86, p 0.005; SPA of all signal-fed optimisers vs 1/N p = 0.525.
* **RQ2** (RL vs convex): rl_allocator 0.95 vs mvo_g5 0.73: mean monthly difference 0.4%, Newey-West t 1.65, p 0.102; rl_meta_allocator 0.87 vs equal_weight 0.94: mean monthly difference -0.3%, Newey-West t -2.46, p 0.016.
* Solvers: MIQP status {'optimal': 178}; fallbacks none.

## C - global

Evaluation 2016-01-01 -> 2025-11-28; walk-forward signals from 2012-01-01.

Walk-forward (deployment) rank IC of the 21-day signals:

| Signal | Rank IC | 95 % CI |
|---|---|---|
| ridge | 0.0009 | [-0.0282, 0.0296] |
| lightgbm | 0.0203 | [-0.0064, 0.0460] |
| momentum_12_1 | 0.0244 | [-0.0097, 0.0602] |
| ensemble | 0.0220 | [-0.0091, 0.0525] |

| Strategy | Sharpe | 95 % CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost/yr |
|---|---|---|---|---|---|---|---|---|
| equal_weight | 0.98 | [0.20, 1.78] | 1.00 | 14.9% | 15.5% | -37.1% | 1.94 | 0.6% |
| risk_parity | 0.96 | [0.18, 1.79] | 1.00 | 13.3% | 14.0% | -35.6% | 2.28 | 0.6% |
| rl_allocator | 0.95 | [0.18, 1.74] | 1.00 | 14.6% | 15.6% | -38.3% | 4.38 | 1.2% |
| hrp | 0.93 | [0.18, 1.77] | 1.00 | 12.2% | 13.3% | -34.3% | 3.63 | 0.9% |
| cvar_l2 | 0.92 | [0.23, 1.67] | 1.00 | 15.1% | 16.9% | -37.0% | 7.58 | 2.2% |
| rl_meta_allocator | 0.90 | [0.18, 1.73] | 1.00 | 12.4% | 14.0% | -35.7% | 4.34 | 1.1% |
| robust_mvo_g5_d1 | 0.90 | [0.19, 1.69] | 1.00 | 12.6% | 14.3% | -35.7% | 3.07 | 0.8% |
| min_var | 0.89 | [0.20, 1.68] | 1.00 | 10.4% | 11.8% | -29.0% | 4.80 | 1.2% |
| mvo_g20 | 0.78 | [0.07, 1.57] | 0.99 | 9.8% | 13.0% | -32.7% | 4.82 | 1.3% |
| black_litterman_g5 | 0.75 | [0.04, 1.51] | 0.99 | 9.6% | 13.5% | -32.6% | 1.45 | 0.4% |
| mvo_g5 | 0.58 | [-0.04, 1.30] | 0.97 | 8.2% | 15.8% | -35.5% | 5.77 | 1.7% |
| miqp_k10 | 0.55 | [-0.05, 1.21] | 0.96 | 7.8% | 16.1% | -33.9% | 6.04 | 1.8% |

* Best in sample: **equal_weight**; deflated Sharpe **0.99**; PBO **0.65**; SPA vs 1/N p = **0.829**; CPCV 'pick the best' mean path Sharpe 0.85 [0.78, 0.92].
* **RQ1** (signals + optimiser vs 1/N / min-variance): cvar_l2 0.92 vs equal_weight 0.98: mean monthly difference 0.0%, Newey-West t 0.13, p 0.900; cvar_l2 0.92 vs min_var 0.89: mean monthly difference 0.4%, Newey-West t 1.81, p 0.074; SPA of all signal-fed optimisers vs 1/N p = 0.705.
* **RQ2** (RL vs convex): rl_allocator 0.95 vs mvo_g5 0.58: mean monthly difference 0.5%, Newey-West t 1.95, p 0.054; rl_meta_allocator 0.90 vs equal_weight 0.98: mean monthly difference -0.2%, Newey-West t -1.93, p 0.056.
* Solvers: MIQP status {'optimal': 184}; fallbacks none.

## Reading this report

* All signals are walk-forward (retrained yearly on past data only); all optimiser inputs are point-in-time.
* RL agents are retrained for each 2-year test fold on earlier data, several seeds, early stopping on the tail of the training data, seed-ensembled; they rebalance weekly, the convex strategies monthly.
* The last 12 months (holdout) are not used anywhere in this report; they are opened once in Phase 7.
