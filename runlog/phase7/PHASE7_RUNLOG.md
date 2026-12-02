# Phase 7 runlog — one-time holdout validation and release

| | |
|---|---|
| Proposal | weeks 19–20: unlock the holdout once; final statistics; independent review; validation report; SYSTEM_DESIGN, model card, benchmark report, README from artifacts, demo; release v2.0 |
| Branch | `phase7` |
| Pre-registration | `config/validation_prereg.json`, SHA-256 `610cb070d962216990acda23a53465ce517c40b49f38608eaa753575160c5b40`, committed in `9f01244` before any code read the holdout |
| Exit gate | the validation ran once against the pre-registration, V6 holds, V1–V5 evaluated and reported; acceptance criteria signed off |
| Status | in progress — results section filled after the workflow run |

## Log

| When (IST) | What |
|---|---|
| 2026-12-02 | Phase 6 merged; branch `phase7`; pre-registration committed first (`9f01244`); `simulate_universe` factored out of the Phase 3 report (no behaviour change; Phase 3 quick still PASS). |
| 2026-12-02/03 | `pfo-phase7` (unlock guard + record, V1–V6, router on holdout instances, paper replay, automated checklist); system-scale leakage test; `pfo-readme` + CI check; README rewritten; docs (system design, ADR-01…10, review checklist); workflow `phase7-validation.yml` (manual trigger only). Synthetic smoke (A, C, quick): gate PASS in 7 min 55 s, V6 max abs dw 0. |
