# ADR-09: A SHA-locked holdout opened once under pre-registration

*Status:* Accepted (Phase 0, used in Phase 7)

## Context

Repeated looks at the test period turn it into a training set.

## Decision

`config/holdout.json` (2025-12-01 -> 2026-11-30) is hash-checked by `pfo.holdout`; every research report truncates to `research_end` and asserts it never touches the holdout. Phase 7 sets `PFO_UNLOCK_HOLDOUT=phase7` in-process only, under `config/validation_prereg.json` committed before the unlock; the unlock record (time, commit, pre-registration hash) is committed even if the run fails; a second run is allowed only as a labelled reproduction with the same pre-registration.

## Consequences

The holdout numbers are a genuine out-of-sample test. Cost: one year is short; the statistics say so (wide CIs).
