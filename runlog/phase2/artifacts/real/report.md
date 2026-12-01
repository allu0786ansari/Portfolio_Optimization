# Phase 2 report - signals with uncertainty, and risk models

Source: **curated**; horizons [5, 21] sessions; decision dates every 5 sessions; CPCV 6 groups / 2 test; generated 2026-12-01T14:51:22+00:00.

## Exit gate

* At least one forecaster passes the rank-IC admission rule (CPCV mean rank IC > 0, bootstrap 95 % CI excluding 0): **PASS** - 17 of 42 (universe, horizon, forecaster) tests admitted; learned models admitted: 12; still significant after Holm adjustment over all 42 tests: 3.

## A - nifty

780 decision dates 2011-01-31 -> 2026-11-25, 26 features, purge/embargo 5 dates.

### 5-day excess return

| Forecaster | Rank IC | 95 % CI | p (Holm) | CPCV paths | ICIR | Hit rate | Q5-Q1 / period | Admitted |
|---|---|---|---|---|---|---|---|---|
| lightgbm | 0.0296 | [0.0134, 0.0462] | 0.001 (0.021) | 0.020..0.026 | 0.52 | 0.507 | 0.2% | **yes** |
| ensemble_ic_weighted | 0.0271 | [0.0102, 0.0432] | 0.001 (n/a) | 0.021..0.029 | 0.48 | 0.505 | 0.2% | **yes** |
| rule_reversal_5d | 0.0246 | [0.0084, 0.0408] | 0.001 (0.021) | 0.025..0.025 | 0.42 | 0.505 | 0.2% | **yes** |
| rule_momentum_12_1 | 0.0203 | [0.0006, 0.0396] | 0.019 (0.546) | 0.020..0.020 | 0.29 | 0.509 | 0.1% | **yes** |
| ridge | 0.0177 | [0.0008, 0.0339] | 0.017 (0.527) | 0.015..0.022 | 0.31 | 0.506 | 0.1% | **yes** |
| chronos_chronos_bolt_small | 0.0114 | [-0.0043, 0.0258] | 0.067 (1.000) | 0.011..0.011 | 0.21 | 0.506 | 0.1% | no |
| rule_low_volatility | 0.0101 | [-0.0101, 0.0305] | 0.170 (1.000) | 0.010..0.010 | 0.14 | 0.501 | 0.1% | no |
| patchtst | 0.0087 | [-0.0072, 0.0247] | 0.143 (1.000) | 0.006..0.012 | 0.16 | 0.500 | 0.1% | no |

IC decay of lightgbm (rank IC vs excess return over k days): 1d 0.025, 5d 0.030, 10d 0.029, 21d 0.031, 42d 0.035, 63d 0.028.

Conformal intervals for **lightgbm** (time-ordered calibration, vol-scaled):

| Target | Coverage | Mean width | Coverage by vol tercile (low / mid / high) |
|---|---|---|---|
| 90% | 90.1% | 11.6% | 90.2% / 90.4% / 89.6% |
| 90%_adaptive | 90.0% | 11.7% | 90.0% / 90.3% / 89.8% |
| 80% | 80.1% | 8.5% | 79.7% / 80.6% / 80.0% |
| 80%_adaptive | 80.1% | 8.6% | 79.3% / 80.6% / 80.3% |

### 21-day excess return

| Forecaster | Rank IC | 95 % CI | p (Holm) | CPCV paths | ICIR | Hit rate | Q5-Q1 / period | Admitted |
|---|---|---|---|---|---|---|---|---|
| rule_momentum_12_1 | 0.0383 | [0.0038, 0.0740] | 0.017 (0.527) | 0.038..0.038 | 0.37 | 0.518 | 0.4% | **yes** |
| ensemble_ic_weighted | 0.0349 | [0.0076, 0.0623] | 0.007 (n/a) | 0.022..0.038 | 0.43 | 0.514 | 0.6% | **yes** |
| chronos_chronos_bolt_small | 0.0324 | [0.0067, 0.0566] | 0.005 (0.190) | 0.032..0.032 | 0.40 | 0.514 | 0.6% | **yes** |
| lightgbm | 0.0274 | [0.0012, 0.0554] | 0.026 (0.637) | 0.015..0.028 | 0.32 | 0.508 | 0.5% | **yes** |
| ridge | 0.0152 | [-0.0141, 0.0448] | 0.169 (1.000) | 0.002..0.018 | 0.17 | 0.506 | 0.1% | no |
| rule_low_volatility | 0.0125 | [-0.0259, 0.0504] | 0.274 (1.000) | 0.012..0.012 | 0.12 | 0.503 | 0.2% | no |
| rule_reversal_5d | 0.0093 | [-0.0055, 0.0245] | 0.117 (1.000) | 0.009..0.009 | 0.11 | 0.503 | 0.2% | no |
| patchtst | -0.0037 | [-0.0203, 0.0130] | 0.667 (1.000) | -0.010..0.001 | -0.05 | 0.496 | -0.0% | no |

IC decay of rule_momentum_12_1 (rank IC vs excess return over k days): 1d 0.026, 5d 0.020, 10d 0.025, 21d 0.038, 42d 0.039, 63d 0.044.

Conformal intervals for **ensemble_ic_weighted** (time-ordered calibration, vol-scaled):

| Target | Coverage | Mean width | Coverage by vol tercile (low / mid / high) |
|---|---|---|---|
| 90% | 89.7% | 24.0% | 89.8% / 89.8% / 89.6% |
| 90%_adaptive | 90.0% | 24.4% | 89.6% / 90.3% / 90.1% |
| 80% | 80.0% | 18.2% | 79.8% / 80.2% / 80.0% |
| 80%_adaptive | 80.1% | 18.3% | 79.2% / 80.4% / 80.5% |

### Risk models

Out-of-sample annualised volatility of the GMV portfolio (monthly, 252-day window):

| Estimator | OOS vol |
|---|---|
| sample | 13.2% |
| ledoit_wolf | 12.9% |
| nonlinear | 12.8% |
| pca_factor_3 | 13.4% |
| ewma_63 | 13.4% |
| selected | 12.9% |

Point-in-time selection used: {'nonlinear': 109, 'ledoit_wolf': 43, 'pca_factor_3': 20, 'ewma_63': 13}.

Regimes (2-state Gaussian HMM, filtered, refitted yearly): risk-off 19.6% of days; next-day market return/vol risk-on 8.7% / 12.6%, risk-off 25.4% / 21.7%.

Co-moments (30 names, 252 days): split-half stability (correlation of entries) co-skewness sample 0.02 vs factor -0.02; co-kurtosis sample 0.55 vs factor 0.61. Storage: co-kurtosis 810,000 entries -> 40,920 unique -> 40,880 after sparsification.

| Stress window | Equal weight | Benchmark |
|---|---|---|
| taper_tantrum_2013 | -12.6% | -12.5% |
| china_deval_2015 | -6.9% | -7.8% |
| covid_crash_2020 | -36.6% | -34.4% |
| rate_shock_2022 | 2.6% | -0.3% |

Bootstrap (4,000 x 21-day) equal-weight scenarios: VaR95 -5.3%, CVaR95 -7.3%.

## B - sp500

801 decision dates 2010-12-31 -> 2026-11-27, 26 features, purge/embargo 5 dates.

### 5-day excess return

| Forecaster | Rank IC | 95 % CI | p (Holm) | CPCV paths | ICIR | Hit rate | Q5-Q1 / period | Admitted |
|---|---|---|---|---|---|---|---|---|
| ensemble_ic_weighted | 0.0278 | [0.0097, 0.0462] | 0.002 (n/a) | 0.023..0.028 | 0.40 | 0.513 | 0.3% | **yes** |
| lightgbm | 0.0236 | [0.0049, 0.0418] | 0.007 (0.270) | 0.011..0.025 | 0.35 | 0.512 | 0.2% | **yes** |
| ridge | 0.0227 | [0.0037, 0.0418] | 0.011 (0.368) | 0.017..0.025 | 0.32 | 0.514 | 0.2% | **yes** |
| chronos_chronos_bolt_small | 0.0211 | [0.0050, 0.0386] | 0.013 (0.442) | 0.021..0.021 | 0.35 | 0.509 | 0.2% | **yes** |
| rule_momentum_12_1 | 0.0196 | [-0.0007, 0.0395] | 0.025 (0.637) | 0.020..0.020 | 0.27 | 0.510 | 0.1% | no |
| rule_reversal_5d | 0.0126 | [-0.0067, 0.0333] | 0.102 (1.000) | 0.013..0.013 | 0.19 | 0.502 | 0.1% | no |
| patchtst | -0.0017 | [-0.0196, 0.0150] | 0.583 (1.000) | -0.004..0.001 | -0.03 | 0.499 | -0.0% | no |
| rule_low_volatility | -0.0237 | [-0.0469, -0.0011] | 0.980 (1.000) | -0.024..-0.024 | -0.29 | 0.490 | -0.4% | no |

IC decay of ensemble_ic_weighted (rank IC vs excess return over k days): 1d 0.014, 5d 0.028, 10d 0.037, 21d 0.048, 42d 0.063, 63d 0.065.

Conformal intervals for **ensemble_ic_weighted** (time-ordered calibration, vol-scaled):

| Target | Coverage | Mean width | Coverage by vol tercile (low / mid / high) |
|---|---|---|---|
| 90% | 89.4% | 10.4% | 88.4% / 90.9% / 88.9% |
| 90%_adaptive | 89.8% | 10.6% | 88.6% / 91.3% / 89.4% |
| 80% | 79.1% | 7.5% | 78.0% / 81.1% / 78.2% |
| 80%_adaptive | 79.6% | 7.6% | 78.1% / 81.6% / 79.2% |

### 21-day excess return

| Forecaster | Rank IC | 95 % CI | p (Holm) | CPCV paths | ICIR | Hit rate | Q5-Q1 / period | Admitted |
|---|---|---|---|---|---|---|---|---|
| ensemble_ic_weighted | 0.0504 | [0.0182, 0.0821] | 0.001 (n/a) | 0.041..0.050 | 0.57 | 0.515 | 1.6% | **yes** |
| chronos_chronos_bolt_small | 0.0384 | [0.0078, 0.0684] | 0.006 (0.240) | 0.038..0.038 | 0.46 | 0.514 | 1.1% | **yes** |
| ridge | 0.0365 | [0.0039, 0.0696] | 0.015 (0.479) | 0.024..0.040 | 0.40 | 0.514 | 1.2% | **yes** |
| lightgbm | 0.0276 | [-0.0021, 0.0580] | 0.034 (0.748) | 0.021..0.028 | 0.31 | 0.513 | 1.3% | no |
| rule_momentum_12_1 | 0.0268 | [-0.0084, 0.0628] | 0.070 (1.000) | 0.027..0.027 | 0.26 | 0.509 | 0.6% | no |
| patchtst | 0.0064 | [-0.0113, 0.0236] | 0.232 (1.000) | 0.001..0.014 | 0.08 | 0.505 | -0.2% | no |
| rule_reversal_5d | -0.0035 | [-0.0203, 0.0137] | 0.657 (1.000) | -0.003..-0.003 | -0.04 | 0.497 | -0.2% | no |
| rule_low_volatility | -0.0305 | [-0.0698, 0.0112] | 0.940 (1.000) | -0.030..-0.030 | -0.27 | 0.488 | -1.6% | no |

IC decay of ensemble_ic_weighted (rank IC vs excess return over k days): 1d 0.014, 5d 0.023, 10d 0.036, 21d 0.050, 42d 0.065, 63d 0.069.

Conformal intervals for **ensemble_ic_weighted** (time-ordered calibration, vol-scaled):

| Target | Coverage | Mean width | Coverage by vol tercile (low / mid / high) |
|---|---|---|---|
| 90% | 89.1% | 22.0% | 89.0% / 90.7% / 87.7% |
| 90%_adaptive | 89.7% | 22.6% | 89.2% / 91.2% / 88.7% |
| 80% | 79.2% | 16.3% | 78.1% / 81.6% / 78.0% |
| 80%_adaptive | 79.5% | 16.6% | 77.8% / 82.1% / 78.8% |

### Risk models

Out-of-sample annualised volatility of the GMV portfolio (monthly, 252-day window):

| Estimator | OOS vol |
|---|---|
| sample | 12.5% |
| ledoit_wolf | 12.1% |
| nonlinear | 12.2% |
| pca_factor_3 | 13.2% |
| ewma_63 | 12.5% |
| selected | 12.3% |

Point-in-time selection used: {'ledoit_wolf': 121, 'nonlinear': 36, 'ewma_63': 12, 'sample': 10, 'pca_factor_3': 10}.

Regimes (2-state Gaussian HMM, filtered, refitted yearly): risk-off 35.4% of days; next-day market return/vol risk-on 10.0% / 11.3%, risk-off 19.4% / 23.4%.

Co-moments (30 names, 252 days): split-half stability (correlation of entries) co-skewness sample -0.16 vs factor -0.30; co-kurtosis sample 0.54 vs factor 0.73. Storage: co-kurtosis 810,000 entries -> 40,920 unique -> 14,888 after sparsification.

| Stress window | Equal weight | Benchmark |
|---|---|---|
| taper_tantrum_2013 | -1.5% | -1.4% |
| china_deval_2015 | -11.3% | -9.9% |
| covid_crash_2020 | -32.9% | -33.4% |
| rate_shock_2022 | -30.5% | -24.1% |

Bootstrap (4,000 x 21-day) equal-weight scenarios: VaR95 -5.7%, CVaR95 -8.6%.

## C - global

825 decision dates 2010-12-31 -> 2026-11-26, 26 features, purge/embargo 5 dates.

### 5-day excess return

| Forecaster | Rank IC | 95 % CI | p (Holm) | CPCV paths | ICIR | Hit rate | Q5-Q1 / period | Admitted |
|---|---|---|---|---|---|---|---|---|
| rule_reversal_5d | 0.0222 | [0.0083, 0.0363] | 0.002 (0.059) | 0.022..0.022 | 0.40 | 0.508 | 0.2% | **yes** |
| rule_momentum_12_1 | 0.0181 | [0.0003, 0.0355] | 0.021 (0.559) | 0.018..0.018 | 0.29 | 0.506 | 0.1% | **yes** |
| ensemble_ic_weighted | 0.0176 | [0.0033, 0.0327] | 0.009 (n/a) | 0.014..0.019 | 0.32 | 0.505 | 0.1% | **yes** |
| lightgbm | 0.0173 | [0.0015, 0.0333] | 0.015 (0.480) | 0.011..0.018 | 0.30 | 0.507 | 0.1% | **yes** |
| ridge | 0.0163 | [0.0014, 0.0319] | 0.018 (0.536) | 0.014..0.018 | 0.29 | 0.504 | 0.1% | **yes** |
| chronos_chronos_bolt_small | 0.0141 | [-0.0001, 0.0274] | 0.020 (0.546) | 0.014..0.014 | 0.31 | 0.505 | 0.1% | no |
| patchtst | -0.0002 | [-0.0135, 0.0133] | 0.515 (1.000) | -0.003..0.004 | -0.01 | 0.502 | 0.0% | no |
| rule_low_volatility | -0.0069 | [-0.0245, 0.0102] | 0.778 (1.000) | -0.007..-0.007 | -0.11 | 0.495 | -0.2% | no |

IC decay of rule_reversal_5d (rank IC vs excess return over k days): 1d 0.018, 5d 0.022, 10d 0.008, 21d 0.006, 42d 0.014, 63d 0.004.

Conformal intervals for **ensemble_ic_weighted** (time-ordered calibration, vol-scaled):

| Target | Coverage | Mean width | Coverage by vol tercile (low / mid / high) |
|---|---|---|---|
| 90% | 89.8% | 11.7% | 89.9% / 90.2% / 89.3% |
| 90%_adaptive | 89.8% | 11.8% | 89.9% / 90.2% / 89.4% |
| 80% | 79.8% | 8.6% | 79.5% / 80.4% / 79.5% |
| 80%_adaptive | 79.8% | 8.6% | 79.3% / 80.4% / 79.6% |

### 21-day excess return

| Forecaster | Rank IC | 95 % CI | p (Holm) | CPCV paths | ICIR | Hit rate | Q5-Q1 / period | Admitted |
|---|---|---|---|---|---|---|---|---|
| lightgbm | 0.0407 | [0.0156, 0.0645] | 0.001 (0.021) | 0.023..0.042 | 0.55 | 0.509 | 1.0% | **yes** |
| ensemble_ic_weighted | 0.0374 | [0.0105, 0.0635] | 0.002 (n/a) | 0.027..0.041 | 0.50 | 0.510 | 1.0% | **yes** |
| rule_momentum_12_1 | 0.0290 | [-0.0047, 0.0598] | 0.032 (0.736) | 0.029..0.029 | 0.33 | 0.510 | 0.4% | no |
| ridge | 0.0229 | [-0.0059, 0.0486] | 0.043 (0.913) | 0.015..0.025 | 0.28 | 0.509 | 0.5% | no |
| chronos_chronos_bolt_small | 0.0196 | [-0.0050, 0.0435] | 0.053 (1.000) | 0.020..0.020 | 0.29 | 0.508 | 0.5% | no |
| rule_reversal_5d | 0.0064 | [-0.0074, 0.0203] | 0.196 (1.000) | 0.006..0.006 | 0.08 | 0.499 | 0.1% | no |
| patchtst | -0.0039 | [-0.0189, 0.0110] | 0.690 (1.000) | -0.007..0.001 | -0.06 | 0.499 | -0.1% | no |
| rule_low_volatility | -0.0117 | [-0.0432, 0.0201] | 0.768 (1.000) | -0.012..-0.012 | -0.13 | 0.494 | -0.9% | no |

IC decay of lightgbm (rank IC vs excess return over k days): 1d 0.024, 5d 0.025, 10d 0.029, 21d 0.041, 42d 0.054, 63d 0.066.

Conformal intervals for **lightgbm** (time-ordered calibration, vol-scaled):

| Target | Coverage | Mean width | Coverage by vol tercile (low / mid / high) |
|---|---|---|---|
| 90% | 89.5% | 24.1% | 89.6% / 90.2% / 88.6% |
| 90%_adaptive | 89.8% | 24.6% | 89.8% / 90.4% / 89.0% |
| 80% | 79.4% | 18.1% | 79.2% / 80.2% / 78.9% |
| 80%_adaptive | 79.7% | 18.3% | 79.3% / 80.5% / 79.3% |

### Risk models

Out-of-sample annualised volatility of the GMV portfolio (monthly, 252-day window):

| Estimator | OOS vol |
|---|---|
| sample | 10.7% |
| ledoit_wolf | 10.0% |
| nonlinear | 10.1% |
| pca_factor_3 | 10.6% |
| ewma_63 | 11.0% |
| selected | 10.1% |

Point-in-time selection used: {'ledoit_wolf': 98, 'nonlinear': 65, 'pca_factor_3': 33}.

Regimes (2-state Gaussian HMM, filtered, refitted yearly): risk-off 27.2% of days; next-day market return/vol risk-on 7.8% / 10.0%, risk-off 20.1% / 18.0%.

Co-moments (30 names, 252 days): split-half stability (correlation of entries) co-skewness sample -0.07 vs factor -0.04; co-kurtosis sample 0.55 vs factor 0.63. Storage: co-kurtosis 810,000 entries -> 40,920 unique -> 40,917 after sparsification.

| Stress window | Equal weight | Benchmark |
|---|---|---|
| taper_tantrum_2013 | -13.5% | -14.1% |
| china_deval_2015 | -10.7% | -10.5% |
| covid_crash_2020 | -36.3% | -35.1% |
| rate_shock_2022 | -18.8% | -16.7% |

Bootstrap (4,000 x 21-day) equal-weight scenarios: VaR95 -4.6%, CVaR95 -6.4%.

## Reading this report

* Scores are cross-sectional (which names beat the universe average), not market timing.
* CPCV trains on data before *and after* each test block (purged and embargoed); this is the proposal's admission test. A walk-forward deployment test of admitted signals follows in Phase 3.
* Chronos is zero-shot; its pretraining corpus may overlap the test period, so its IC is weaker evidence than that of the re-trained models.
* The rule forecasters (momentum, low volatility, reversal) are textbook factors, not discoveries.
