# ADR-06: README and report tables are generated from artifacts

*Status:* Accepted (Phase 7)

## Context

v1's README contradicted its own results.

## Decision

Every phase report (`pfo-phaseN`) writes `summary.json` and `report.md` from the run; `pfo-readme` writes the README's results, status and provenance blocks from the committed `runlog/phaseN/artifacts/real/summary.json` files with SHA-256 provenance, and CI runs `pfo-readme --check`.

## Consequences

The README cannot silently drift from the evidence. Cost: prose around the generated blocks still needs a human.
