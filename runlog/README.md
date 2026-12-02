# Run log

This folder is the project's lab notebook. Every phase of the v2 build
(proposal: `Document/portfolio_optimization_proposal_v2.docx`) gets its own
sub-folder with three things:

| File | Purpose |
|---|---|
| `phaseN/PHASEn_RUNLOG.md` | Phase *n* runlog: what was done, why, what was run, what came out, what is still open. |
| `phaseN/PHASEn_HOW_TO_RUN.md` | Instructions to run **that phase only** on your machine (Windows / VS Code first). |
| `phaseN/artifacts/` | Small outputs of the phase (reports, JSON, CI logs). Data and models are regenerated, never committed. |

Current files: [`phase0/PHASE0_RUNLOG.md`](phase0/PHASE0_RUNLOG.md) · [`phase0/PHASE0_HOW_TO_RUN.md`](phase0/PHASE0_HOW_TO_RUN.md) · [`phase1/PHASE1_RUNLOG.md`](phase1/PHASE1_RUNLOG.md) · [`phase1/PHASE1_HOW_TO_RUN.md`](phase1/PHASE1_HOW_TO_RUN.md) · [`phase2/PHASE2_RUNLOG.md`](phase2/PHASE2_RUNLOG.md) · [`phase2/PHASE2_HOW_TO_RUN.md`](phase2/PHASE2_HOW_TO_RUN.md) · [`phase3/PHASE3_RUNLOG.md`](phase3/PHASE3_RUNLOG.md) · [`phase3/PHASE3_HOW_TO_RUN.md`](phase3/PHASE3_HOW_TO_RUN.md) · [`phase4/PHASE4_RUNLOG.md`](phase4/PHASE4_RUNLOG.md) · [`phase4/PHASE4_HOW_TO_RUN.md`](phase4/PHASE4_HOW_TO_RUN.md) · [`phase5/PHASE5_RUNLOG.md`](phase5/PHASE5_RUNLOG.md) · [`phase5/PHASE5_HOW_TO_RUN.md`](phase5/PHASE5_HOW_TO_RUN.md) · [`phase6/PHASE6_RUNLOG.md`](phase6/PHASE6_RUNLOG.md) · [`phase6/PHASE6_HOW_TO_RUN.md`](phase6/PHASE6_HOW_TO_RUN.md) · [`phase7/PHASE7_RUNLOG.md`](phase7/PHASE7_RUNLOG.md) · [`phase7/PHASE7_HOW_TO_RUN.md`](phase7/PHASE7_HOW_TO_RUN.md)

Consolidated record of all phases: [`COMPLETE_RUNLOG.md`](COMPLETE_RUNLOG.md).

## Branch strategy

Each phase is built on its own branch from the current `main`, and is merged into
`main` (fast-forward) as soon as its exit gate passes:

```
main ─┬─ phase0 ─► merged 2026-12-01
      ├─ phase1 ─► merged 2026-12-01
      ├─ phase2 ─► merged 2026-12-02
      ├─ phase3 ─► merged 2026-12-02
      ├─ phase4 ─► merged 2026-12-02
      ├─ phase5 ─► merged 2026-12-02
      ├─ phase6 ─► merged 2026-12-02
      └─ phase7 ─► tag v2.0.0
```

* `phaseN` branches from `main` after `phaseN-1` has been merged.
* CI runs on every push to every branch (Ubuntu + Windows); a phase is merged only when CI is green
  and its exit gate passes.

## Status

| Phase | Weeks | Branch | Goal | Exit gate | Status |
|---|---|---|---|---|---|
| 0 Remediate | 1–2 | `phase0` | Fix v1 defects; leakage-safe core; CI green | Leakage suite passes on v1 data; CI < 10 min | ✅ done — exit gate passed on fresh real data; CI green; **merged to `main` 2026-12-01** |
| 1 Data & backtester | 3–5 | `phase1` | PIT data, calendars, FX, event-driven simulator, CPCV | 1/N and min-var reproduce reference stats | ✅ done — exit gate passed on fresh real data on GitHub and on Windows (engines agree to 6.7e-16); CI green; **merged to `main` 2026-12-01** |
| 2 Signals & risk | 6–8 | `phase2` | Forecasters, conformal, regimes, risk models | ≥ 1 forecaster passes rank-IC rule | ✅ done — exit gate passed on real data (17/42 admitted, 3 after Holm); CI green; run locally by the user; **merged to `main` 2026-12-02** |
| 3 Classical & RL | 9–10 | `phase3` | Convex/robust/CVaR/HRP/BL/MIQP; redesigned RL | Strategy CPCV report with DSR/PBO | ✅ exit gate passed on real data (holdout locked from 2025-12-01); RQ1 and RQ2 answered: no significant gain over 1/N; CI green; run locally by the user; **merged to `main` 2026-12-02** |
| 4 Quantum track | 11–14 | `phase4` | IR compiler, QUBO/HUBO, simulators, hardware | Pre-registered benchmark executed | ✅ exit gate passed on real instances (36 instances × 30 seeds, pre-registration hash 24e3e187…); RQ3: no quantum or quantum-inspired advantage; hardware not run (no credentials); CI green; user's local run PASS; merged to `main` |
| 5 Solver Router | 15–16 | `phase5` | Adapters, race/learned policies, certificates | Router regret target met | ✅ exit gate passed on real held-out instances (median regret 0.000 %, 100 % within 1 %, 0 infeasible, CPU 0.45 s vs 9.34 s race-all); the safety net alone is as good; CI green; user's local run PASS; merged to `main` |
| 6 Production | 17–18 | `phase6` | API v2, async jobs, MLOps, monitoring, paper trading | Load test meets SLOs; alert drills pass | ✅ exit gate passed on real data (classical p50 12 ms / p99 71 ms, job status p99 12 ms, 0 errors; 8/8 alert drills); 2 promotion-safety bugs found by the real run and fixed; RQ5 yes within scope; CI green; user's local run PASS; merged to `main` |
| 7 Validate & publish | 19–20 | `phase7` | Holdout unlock, reports, docs, demo | Acceptance criteria signed off | ✅ holdout opened once (run 46950750218): validation gate PASS, V6 holds, 5/6 pre-registered predictions hold (V2 misses for India's min-variance); README generated from artifacts; docs and acceptance matrix written; awaiting the owner's local run and sign-off, then merge and tag `v2.0.0` |

## Platforms

Primary development platform: **Windows 11 + VS Code + PowerShell**. Each phase's
`PHASEn_HOW_TO_RUN.md` gives VS Code steps and `.\tasks.ps1 <task>` commands first, and
`make <task>` for Linux/macOS. CI runs Linux and Windows jobs on every push.
Docker Desktop (WSL 2 backend) is needed only for the container services
(MLflow server, Airflow, full stack).

## v1 → v2 replacement tracker

Phases are developed and run one at a time; each replaces the old v1 parts it covers.

| v1 component | Replaced in | Status |
|---|---|---|
| Market data download (`data/ingestion/fetch_data.py`) | Phase 0 (`pfo-download`, fresh) → Phase 1 (pools, FX, macro, `pfo-curate`, optional DVC) | ✅ done — `fetch_data.py` deleted |
| v1 features (`feature_engineering.py`, `data/processed`) | Phase 0 (causal features) → Phase 1 (versioned registry `pfo-features`) | ✅ done — deleted in Phase 2 |
| Walk-forward backtest + results (`backtesting/`) | Phase 0 (corrected engine) → Phase 1 (event-driven engine, CPCV, PBO/DSR/SPA) | ✅ done |
| RL environment / training (`models/rl_agent/`) | Phase 0 (timing fix) → Phase 3 (`pfo.rl.allocator`: allocator + meta-allocator, walk-forward) | ✅ done — `models/rl_agent/` kept only for the legacy v1 API until Phase 6 |
| Macro features (`macro_features.py`) | Phase 1 (`macro@v1`, PIT as-of join) | ✅ done — file deleted |
| 20 + 20 fixed v1 tickers (survivorship bias) | Phase 1 (candidate pools incl. former members + PIT eligibility) | ✅ done |
| LSTM / ARIMA forecasting (`models/forecasting/`) | Phase 2 (`pfo.signals`: rules, Ridge, LightGBM, PatchTST, Chronos, ensemble, conformal) | ✅ done — deleted |
| Markowitz / Black-Litterman (`models/classical/`) | Phase 3 (`pfo.optimizers`: MV, robust, CVaR, RP, HRP, BL, MIQP) | ✅ done — `models/classical/` kept only for the legacy v1 API until Phase 6 |
| API, dashboard, Airflow, monitoring (`serving/`, `dashboard/`, `mlops/`) | Phase 0 (defect fixes) → Phase 6 (rebuild) | ✅ done |
| README, SYSTEM_DESIGN | Phase 7 (`pfo-readme`, `docs/SYSTEM_DESIGN.md`) | ✅ rewritten; README results generated from artifacts |

## Conventions

* Dates are ISO (YYYY-MM-DD), times IST unless stated.
* Every number quoted in a RUNLOG must come from an artifact in that phase's `artifacts/`
  folder or from a command whose exact invocation is written next to it.
* Synthetic-data results are always labelled as such; they prove plumbing, not performance.
