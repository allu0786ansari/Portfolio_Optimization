# Phase 3 runlog — Classical optimisers & RL (proposal Weeks 9–10)

| | |
|---|---|
| Branch | `phase3` (from `main` @ `e8089eb`, after the Phase 2 merge) |
| Dates | 2026-12-02 |
| Exit gate (proposal §12) | *Strategy CPCV report with DSR/PBO* |
| Result | **PASS on real data** — report with DSR, PBO, SPA and CPCV for all three universes, holdout untouched (workflow run [46730335080](https://github.com/allu0786ansari/Portfolio_Optimization/actions/runs/46730335080), [report](artifacts/real/report.md)) |
| How to run | [`PHASE3_HOW_TO_RUN.md`](PHASE3_HOW_TO_RUN.md) |
| Merged | into `main` on 2026-12-02, after the user's local run (local outputs stay in `reports/`, not committed) |

## 1. Environment

Development in the cloud sandbox (Python 3.12, uv 0.11.32); real data on GitHub Actions
(`phase3-real-data.yml`: download → curate → features → leakage suites → tests → `pfo-phase3` → commit →
gate check). New core dependency: **pyscipopt 6.3.0** (SCIP, open-source MIQP solver; wheels for Windows
Python 3.11–3.13). Runtime of the real report: 22 min (MIQP 3–4 min and RL ~4 min per universe).

## 2. What was built

### 2.1 Holdout lock (proposal §12)

`config/holdout.json` fixes the final holdout at **2025-12-01 onward** (12 months before the data end at the
start of Phase 3). `pfo.holdout` checks the file's SHA-256 against a constant in code, so editing the date
fails every run; `research_end()` cuts each curated universe before it (`CuratedData.until`), and
`assert_outside_holdout()` guards evaluations. Only `PFO_UNLOCK_HOLDOUT=phase7` opens it (Week 19).
Honesty note: the Phase 1 and Phase 2 reports, produced before the lock, did include these months; they did
not select any Phase 3 parameter.

### 2.2 Week 9 — walk-forward signals and the optimiser family

| Module | What it does |
|---|---|
| `signals/walkforward.py` | deployable signals: Ridge and LightGBM retrained every January on an expanding window (purged), 12-1 momentum, PIT IC-weighted ensemble; scores → expected 21-day excess return `mu` and 80 % conformal half-width (time-ordered calibration) |
| `optimizers/convex.py` | mean-variance with an L1 turnover penalty; robust MV with `δ‖Ω^½w‖₂`, Ω = conformal widths²; CVaR LP (Rockafellar–Uryasev, HiGHS); risk parity (log-barrier); Black-Litterman posterior (views = ML forecasts, view variance from conformal widths); **cardinality MIQP** (exactly K names, SCIP) with a top-K fallback; every solve has a counted equal-weight fallback |
| `optimizers/hrp.py` | Hierarchical Risk Parity |
| `strategies/optimized.py` | the strategies on the PIT universe: Ledoit-Wolf risk (Phase 2's winner), 15 % cap, 10 bps turnover penalty, `History.context` carries the point-in-time `mu`/`width` |

### 2.3 Week 10 — RL redesign (proposal §11)

`rl/allocator.py`: **asset allocator** (one slot per eligible name; per-slot signal score, width, volatility,
momentum, current weight; market state = filtered risk-off probability, 21-day return, 63-day volatility;
action = logits + a learned *temperature*; softmax over eligible slots, capped-simplex projection) and
**meta-allocator** (blends the targets of 1/N, min-variance, risk parity, MVO, robust MVO). Weekly steps, timing
contract (observe *t*, trade *t+1*, earn *t+2…t+6*), costs on drifted weights, reward = **differential Sharpe
ratio** scaled by its standard deviation on the training rows. Protocol: 5 walk-forward test folds (2016–17, …,
2024–holdout), training on all earlier OOS-signal weeks minus a purge, 3 seeds × 20k PPO steps, early stopping on
the last 20 % of the training weeks, seed ensemble (mean portfolio) on the test fold.

## 3. Results

### 3.1 Tests

```
ruff / mypy (56 files)          -> clean
pytest tests/leakage            -> 30 passed (Phase 0-3)
pytest tests                    -> 253 passed, 21 skipped (need data); real-data run: 270 passed
```

New tests: optimiser properties (MV → min-variance as γ→∞; turnover penalty pins w0; robust penalty
avoids uncertain names; CVaR lowers tail loss vs 1/N; ERC contributions equal; HRP cluster parity; BL →
prior without views, → views when certain; **MIQP equals brute-force enumeration**); RL timing (period return
= rows t+2…t+6), no access to later returns, walk-forward training unaffected by the test fold's future;
signal book PIT under altered future targets; strategies ignore future signals; holdout lock (tamper, unlock,
research view).

### 3.2 Real data — evaluation 2016-01 → 2025-11 (before the holdout)

**Walk-forward rank IC of the 21-day signals** (the deployment test of Phase 2):

| | Ridge | LightGBM | Momentum 12-1 | Ensemble |
|---|---|---|---|---|
| A nifty | 0.018 | 0.020 | 0.035 | 0.031 |
| B sp500 | **0.041** ✓ | 0.015 | 0.026 | **0.033** ✓ |
| C global | 0.001 | 0.020 | 0.024 | 0.022 |

✓ = 95 % CI excludes zero. Only the US Ridge/ensemble signals remain significant when deployed walk-forward;
the Phase 2 CPCV admissions (which trained on data around each test block) overstate deployable skill.

**Net Sharpe ratios** (event engine, next-open execution, full costs):

| Strategy | A nifty | B sp500 | C global |
|---|---|---|---|
| equal weight | 0.85 | 0.94 | **0.98** |
| min-variance | **0.99** | 0.69 | 0.89 |
| risk parity | 0.89 | 0.90 | 0.96 |
| HRP | 0.93 | 0.83 | 0.93 |
| MVO γ = 5 | 0.73 | 0.73 | 0.58 |
| MVO γ = 20 | 0.86 | 0.73 | 0.78 |
| robust MVO | 0.87 | 0.82 | 0.90 |
| CVaR | 0.86 | 0.93 | 0.92 |
| Black-Litterman | 0.87 | 0.78 | 0.75 |
| MIQP K = 10 | 0.80 | 0.73 | 0.55 |
| RL allocator | 0.81 | **0.95** | 0.95 |
| RL meta-allocator | 0.89 | 0.87 | 0.90 |

**Overfitting statistics:** PBO 0.47 (A), 0.30 (B), 0.65 (C); SPA vs 1/N p = 0.76 / 0.66 / 0.83; deflated
Sharpe of the in-sample best 0.99–1.00 (all long-only equity strategies clear "SR > 0").

**RQ1 — do ML forecasts improve cost-adjusted performance over 1/N and min-variance?** **No, not
significantly.** Best signal-fed optimiser vs 1/N: robust MVO (A) −0.1 %/month (p 0.33), CVaR (B) +0.0 %
(p 0.74), CVaR (C) +0.0 % (p 0.90); SPA of all six signal-fed optimisers vs 1/N p = 0.53–0.71. Against
min-variance the signal-fed CVaR wins in the US (+0.8 %/month, p 0.005) — but that is min-variance losing, not
the signals winning. The risk-only optimisers (min-variance, risk parity, HRP) deliver what the proposal
expected: lower volatility (11.8–18.4 % vs 15.5–20.8 % for 1/N) and smaller drawdowns (A: −29 % vs −43 %).
Signal-heavy, concentrated portfolios (MVO γ = 5, MIQP) are the worst performers — they turn weak, noisy
forecasts into high turnover (4.6–6.0×/yr).

**RQ2 — does a correctly specified RL allocator beat convex optimisers fed with the same signals?** It beats
MVO γ = 5 by +0.3 to +0.5 %/month (p 0.24 / 0.10 / 0.05) — **but the RL allocator is 1/N in disguise**: daily
return correlation with equal weight 0.989 / 0.998 / 0.996, tracking error 1.4–2.8 %/yr, at 2–3× the
turnover. It learned that the signals are not worth acting on. The **meta-allocator does not beat the best
convex strategy** (−0.0 %/month vs min-variance in A, p 0.93; −0.3 % vs 1/N in B, p 0.016; −0.2 % in C,
p 0.06). Hypothesis "RL is more useful as a meta-allocator" — **not supported** on these data.

**Solvers:** MIQP solved to proven optimality in all 536 decisions (174 / 178 / 184), no fallbacks in any
optimiser.

### 3.3 What this means for the rest of the project

1. The bar for Phase 4–5 is **1/N (and min-variance for risk)**, not mean-variance. A quantum or quantum-inspired
   solver that finds the MIQP optimum faster does not improve these portfolios, because the objective's inputs
   (μ) carry little deployable information; the value of the quantum track is in solving hard discrete
   problems (cardinality, lots, higher moments) at least as well as SCIP, which is now the measured baseline.
2. Risk-based allocation (min-variance, risk parity, HRP) is where robust gains are: same or slightly lower
   Sharpe, materially lower volatility and drawdown.
3. Signals: momentum is the most stable component; ML models add little out of sample outside the US.

## 4. Decisions taken

| Decision | Why |
|---|---|
| Lock the holdout as a fixed date with a hash check | proposal §12; "last 12 months" would move with every download |
| Walk-forward (yearly) signals for backtests, not the CPCV predictions of Phase 2 | CPCV trains on data after the test block; fine for admission, not for a deployable backtest |
| Ledoit-Wolf for every optimiser | Phase 2's out-of-sample winner in B and C, near-best in A; one risk model keeps comparisons about the optimiser |
| 15 % cap, 10 bps turnover penalty for all optimisers | identical constraints across the family; the event engine still charges the full cost model |
| RL: weekly steps; convex: monthly | ~10× more decisions for RL to learn from; both pay identical costs in the same engine |
| Signal-fed MVO kept although it loses | it is the RQ1/RQ2 comparator the proposal specifies |
| SCIP instead of Gurobi | open source, Windows wheels, proven optimality on every instance here |

## 5. Not done here / handed to later phases

* Projection layer with cvxpylayers (differentiable constraints in the policy) — not needed: the capped-simplex
  projection is exact for the constraints used; revisit with sector/turnover constraints in Phase 6.
* Regime-conditioned covariance and strategy switching — the HMM risk-off probability is an RL observation only.
* Multi-period optimisation (proposal §8.9) and QUBO/HUBO formulations — **Phase 4** (quantum track), with
  SCIP/MIQP results from this phase as the classical reference.
* Holdout evaluation of every Phase 3 strategy — Phase 7.
