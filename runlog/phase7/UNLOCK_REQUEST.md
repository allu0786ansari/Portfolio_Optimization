# Holdout unlock request

Committing this file on branch `phase7` starts the workflow **Phase 7 - one-time holdout validation**
(`.github/workflows/phase7-validation.yml`), which opens the locked holdout (2025-12-01 -> 2026-11-30) once.

| | |
|---|---|
| Requested | 2026-12-03 (IST) |
| Authorised by | the project owner's instruction to start Phase 7 after the Phase 6 gate passed |
| Pre-registration | `config/validation_prereg.json`, SHA-256 `610cb070d962216990acda23a53465ce517c40b49f38608eaa753575160c5b40` (committed in `9f01244`) |
| Holdout lock | `config/holdout.json`, SHA-256 `00ee2fb3d57394a2010f85e81c8422c48e0c9f86c5e3c49087ab383caa904ee0` |
| Code | the commit that adds this file; CI green on Linux for the parent commit `65e1ebc` (Phase 7 synthetic smoke PASS, README check PASS) |
| Pipeline | `pfo-phase7 --source curated --unlock`: Phase 3 `simulate_universe` with the Phase 3 settings on A/B/C, V1-V6, router on holdout instances, paper replay |

The unlock record (`runlog/phase7/artifacts/real/UNLOCK_RECORD.json`) is written before any holdout row is read
and is committed by the workflow even if the run fails. Any later run is a labelled reproduction.
