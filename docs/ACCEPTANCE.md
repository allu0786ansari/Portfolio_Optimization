# Acceptance — v2.0.0 against the proposal's deliverables (§21)

Status as of 2026-12-03. **Met** = the criterion is satisfied by committed evidence; **partial** = the core is met,
a named part is not; **not met** = not done, with the reason. Evidence paths are relative to the repository root.

## 1. Deliverables

| Deliverable | Acceptance criterion (§21) | Status | Evidence / gap |
|---|---|---|---|
| Corrected v1 baseline report | re-run with correct timing and non-overlapping windows; differences to v1 explained | **Met** | `runlog/phase0/artifacts/real/report.md`; v1 headline retracted in README and `runlog/phase0/PHASE0_RUNLOG.md` §3.4 |
| Data platform and feature store | contracts and leakage suite pass | **Met** | leakage suites in CI on every push (Linux + Windows); `runlog/phase1/artifacts/real/` |
| | datasets reproducible from DVC hashes | **Partial** | every download writes `data/raw/_manifest.json` with per-file SHA-256, committed next to every real run; DVC is optional and local (`data-version` task) — no shared DVC remote and no Feast feature store (ADR-05) |
| Strategy research report | CPCV, DSR, PBO, SPA for all strategies; RQ1–RQ2 answered | **Met** | `runlog/phase3/artifacts/real/report.md`; confirmed on the holdout (V1, V3) |
| Quantum benchmark report + open dataset | protocol §9.5 followed; RQ3 answered | **Met** | pre-registration `24e3e187…`; `runlog/phase4/artifacts/real/`; `docs/BENCHMARK_REPORT.md` |
| | QOBLIB submission made | **Not met** | needs an external submission by the owner; instances are reproducible from code + data, not yet exported as a standalone dataset |
| | hardware runs | **Not met** (optional in the protocol) | adapters exist; no D-Wave / IBM credentials were provided |
| Solver Router service | regret, feasibility and latency targets met; RQ4 answered | **Met** | `runlog/phase5/artifacts/real/`; re-confirmed on holdout instances (V4) |
| Production stack | staging deployment | **Partial** | Docker Compose stack, container smoke test in CI and the load test on GitHub's Linux runners; no cloud staging environment |
| | SLOs met in load tests; alert drills documented; RQ5 answered | **Met** | `runlog/phase6/artifacts/real/` (p50 12 ms, p99 71 ms, 0 errors; 8/8 drills); `docs/runbooks/RUNBOOK.md` |
| Documentation | SYSTEM_DESIGN, model card, ADRs, runbooks; README generated from artifacts | **Met** | `docs/RESULTS.md` (results report), `docs/SYSTEM_DESIGN.md`, `docs/MODEL_CARD.md`, `docs/adr/`, `docs/runbooks/RUNBOOK.md`; `pfo-readme` + CI check `pfo-readme --check` |
| Demo | 5-minute video: request → router decision → certified result → dashboard and monitoring | **Not met** | script ready in `docs/DEMO.md`; the recording needs the owner's screen |
| Holdout validation (§12, Phase 7) | holdout opened once under pre-registration; final statistics; independent review | **Met** (automated part) | `runlog/phase7/artifacts/real/` — unlock record, gate PASS, V6 holds, 5/6 predictions hold; manual review items below |

## 2. Research questions — final answers

| RQ | Answer | Evidence |
|---|---|---|
| RQ1 Do modern classical optimisers beat 1/N after costs? | **No.** SPA p ≥ 0.66 on the research window and ≥ 0.12 on the holdout in every universe. | Phase 3; Phase 7 V1 |
| RQ2 Does redesigned RL beat MVO on the same signals? | **No.** p = 0.05–0.24 (research); RL returns correlate 0.99 with 1/N in both windows. | Phase 3; Phase 7 V3 |
| RQ3 Where are quantum / quantum-inspired solvers competitive? | Nowhere better than classical at the sizes that fit; native higher-order encodings and constraint-preserving mixers are the useful ideas. | Phase 4 |
| RQ4 Does a router give best-of-breed with bounded regret? | **Yes**, at 5 % of race-all CPU — but the classical safety net alone also reaches zero median regret on these problems. | Phase 5; Phase 7 V4 |
| RQ5 Can the platform run continuously with monitored drift and safe promotion? | **Yes, within scope** (single host, simulated brokers, time-compressed replay); paper tracks the engine in both windows. | Phase 6; Phase 7 V5 |

## 3. Independent review — sign-off

Automated items (`docs/validation/REVIEW_CHECKLIST.md`, sections A–C) passed in the validation run
(`runlog/phase7/artifacts/real/report.md`). The manual items need a reviewer who did not write the code:

| # | Item | Result | Reviewer | Date |
|---|---|---|---|---|
| A2 | pre-registration committed before the unlock (`9f01244` before `fd00e37`) | | | |
| A4 | Phase 3–6 summaries end before 2025-12-01 | | | |
| B2 | no strategy / signal / cost change between the Phase 3 merge and the unlock commit | | | |
| B3 | selector version unchanged since Phase 5 | | | |
| B5 | deviations listed and justified (`runlog/phase7/PHASE7_RUNLOG.md`) | | | |
| C5 | spot check: one Sharpe and one paired test recomputed from `holdout_returns.csv` | | | |
| C6 | `data_manifest.json` present with the results | | | |
| D1 | README, model card and benchmark report claim nothing the artifacts do not show | | | |
| D2 | limitations stated | | | |

Release: the owner's local run passed on 2026-12-03 and the owner approved the merge; `v2.0.0` tagged.
The manual review items above remain open for an independent reviewer.

Owner acceptance of v2.0.0: ____________________ (name, date)
