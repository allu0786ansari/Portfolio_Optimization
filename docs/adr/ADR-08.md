# ADR-08: File-based model registry with a hash-chained audit log

*Status:* Accepted (Phase 6)

## Context

Promotion decisions must be auditable and tamper-evident; MLflow's registry does not chain its history.

## Decision

`pfo.mlops.registry.Registry`: versions, aliases (champion/challenger/shadow/canary), and an append-only audit log where each entry carries the hash of the previous one; a cross-process file lock makes writes atomic (also on Windows).

## Consequences

`verify_audit()` detects any edit. Promotion is gated statistically (DSR, Holm-corrected paired test, uplift) and staged (shadow -> canary -> promote) with automatic rollback on alerts.
