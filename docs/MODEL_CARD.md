# Model card — Portfolio Optimization Engine v2.0

Covers the models the system serves or uses for decisions: the **allocation champion** (served by
`POST /v2/allocate` and traded by the paper trader), the **challenger family** it is compared with, the
**RL allocators**, and the **solver-router selector** (served by `POST /v2/optimize`).

## 1. Overview

| | |
|---|---|
| Owner | Allaudin Ansari (project owner) |
| Version | v2.0.0 (registry: `equal_weight@v1` champion in A and B; router selector `router-selector/1`) |
| Task | long-only portfolio weights for equity universes A (India, INR), B (US, USD), C (global, USD); monthly rebalancing |
| Decision rule of the champion | **equal weight (1/N)** over the point-in-time eligible names |
| Why 1/N | no candidate beat it with statistical confidence on the research window (Phase 3) — see §5 |
| Licence | MIT (code); market data from Yahoo Finance, not redistributed |

## 2. Intended use

* Research and education: a reproducible, leakage-tested comparison of allocation methods, and a reference
  implementation of an evaluated, monitored allocation service.
* Paper trading (simulated broker in India; Alpaca paper in the US when credentials are set).

**Out of scope:** investment advice; live trading with real money; intraday trading; universes outside the
curated pools; short selling or leverage.

## 3. Models

| Model | What it does | Inputs | Training |
|---|---|---|---|
| `equal_weight` (champion) | 1/N over eligible names, monthly | eligibility mask | none |
| Challengers (`min_var`, `risk_parity`, `hrp`, `mvo_g5`, `mvo_g20`, `robust_mvo_g5_d1`, `cvar_l2`, `black_litterman_g5`, `miqp_k10`) | convex / MIQP optimisers | trailing returns; walk-forward signals (μ, conformal width) for the signal-fed ones | covariance estimated on trailing windows; signals retrained each January on past data |
| `rl_allocator`, `rl_meta_allocator` | PPO policy over weights (allocator) or over base strategies (meta) | features, signals, base-strategy weights | walk-forward folds (2016, 2018, 2020, 2022, 2024), 3 seeds, 20,000 steps each |
| Router selector | predicts per-solver quantiles of optimality gap and time; picks solvers under an SLA | 15 problem features (size, class, conditioning, encoding, …) | 240 instances, month-ends 2011–2018 (Phase 5) |

## 4. Data

Daily OHLCV, benchmarks (total-return ETF proxies), FX and macro series from Yahoo Finance, 2010 → present.
Point-in-time universes from candidate pools that include former index members; eligibility uses only past data
(listing age, liquidity, price coverage). Known issues are recorded per universe in the quality cards
(`runlog/phase1/artifacts/real/<universe>/quality.json`): bad ticks repaired or quarantined, delisted names valued
at their last price. Survivorship is reduced, not eliminated (pools are built from today's knowledge of past
members).

## 5. Evaluation

All returns net of commission, half-spread and square-root market impact, executed at the next open.

### 5.1 Research window (Phase 3, 2016-01 → 2025-11, holdout locked)

| Universe | 1/N Sharpe | Best strategy (Sharpe) | SPA (all vs 1/N) p | PBO |
|---|---|---|---|---|
| A India | 0.85 | min_var (0.99) | 0.758 | 0.47 |
| B US | 0.94 | rl_allocator (0.95) | 0.658 | 0.30 |
| C global | 0.98 | equal_weight (0.98) | 0.829 | 0.65 |

RL allocators' daily returns correlate 0.989–0.998 with 1/N: the learned policies converge to near-equal
weights. The promotion gate (DSR ≥ 0.95, Holm-adjusted paired p < 0.05, ≥ 5 % Sharpe uplift) archived all 10
challengers in Phase 6.

### 5.2 Locked holdout (Phase 7, 2025-12-01 → 2026-11-30, opened once)

Pre-registration `config/validation_prereg.json` (SHA-256 `610cb070d962…`); unlocked once on 2026-12-02 by
workflow run 46950750218 (`runlog/phase7/artifacts/real/`). Same pipeline and settings as Phase 3.

| Universe | 1/N holdout Sharpe (95 % CI) | Best on the holdout (Sharpe) | SPA (all vs 1/N) p | 1/N research Sharpe |
|---|---|---|---|---|
| A India | 0.28 [−1.62, 2.34] | equal_weight (0.28) | 0.924 | 0.85 |
| B US | 0.69 [−0.92, 2.74] | min_var (1.36; monthly paired p vs 1/N 0.87) | 0.122 | 0.94 |
| C global | 0.60 [−1.32, 2.59] | rl_allocator (0.65) | 0.764 | 0.98 |

Pre-registered predictions: V1 no strategy beats 1/N — **holds**; V2 no collapse vs the research distribution —
**does not hold** for India's min-variance (−0.25 vs a 5 % band floor of −0.20; 1/N inside everywhere);
V3 RL ≈ 1/N (correlation 0.992–0.995) — **holds**; V4 router targets on holdout instances — **holds**;
V5 paper tracks the backtest engine (correlation 1.000 / 0.993) — **holds**; V6 decisions before the holdout
unchanged when holdout data are added — **holds** (max difference 0).

### 5.3 Router selector

Phase 5 held-out instances (2019–2025, 120): median regret 0.000 %, 100 % within 1 %, 0 infeasible, 0.45 CPU-s
per request (racing all solvers: 9.34 s). The classical safety net alone also reaches zero median regret on these
instances; regret is bounded by certificate + polish + safety net, not by the selection.

## 6. Monitoring and lifecycle

Per rebalance: PSI of six key features (63-session window vs a 3-year reference), 21-day rank IC of the
registered forecast, rolling 63-day paper Sharpe vs the 5th percentile of the backtest distribution; service
latency, error rate, safety-net share and spend via Prometheus. Alerts and their thresholds are in
`config/operations.json`; each alert is drilled. Challengers enter through the statistical gate, then shadow
(2 cycles) and a 25 % canary (2 cycles); blocking alerts stop promotion and roll back a canary. All transitions
are in the hash-chained registry audit log.

## 7. Limitations and risks

* **No demonstrated edge.** Nothing in the system beat 1/N with statistical confidence; any reported Sharpe of a
  challenger above 1/N is within noise.
* **Short holdout.** One year of data; 95 % confidence intervals on one-year Sharpe ratios span about ±2.
* **Data.** Yahoo Finance history is revised; corporate actions and delistings are handled best-effort.
* **Costs.** The impact model is calibrated from public liquidity data, not from own fills.
* **RL reproducibility.** PyTorch training is not bit-identical across CPUs; RL results vary slightly by machine.
* **Quantum solvers.** Evaluated on simulators only (≤ 16 qubits); hardware adapters are untested on hardware.
* **Single host.** Job queue and registry are single-host (ADR-07, ADR-08).

## 8. Ethical considerations

Weights produced here are not advice. Paper trading only; credentials for brokers and quantum providers come
from environment variables and are never stored. No personal data is processed.
