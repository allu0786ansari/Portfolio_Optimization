# Architecture decision records

| ADR | Decision | Status |
|---|---|---|
| [ADR-01](ADR-01.md) | A solver-independent problem IR is the contract between strategies and solvers | Accepted (Phase 4-5) |
| [ADR-02](ADR-02.md) | Quantum and long-running solves are asynchronous jobs | Accepted (Phase 6) |
| [ADR-03](ADR-03.md) | Training never runs in the API process | Accepted (Phase 6) |
| [ADR-04](ADR-04.md) | A classical safety net runs alongside every non-deterministic solver | Accepted (Phase 5) |
| [ADR-05](ADR-05.md) | Everything versioned - with a lighter stack than proposed | Accepted with deviation (Phase 1, 6) |
| [ADR-06](ADR-06.md) | README and report tables are generated from artifacts | Accepted (Phase 7) |
| [ADR-07](ADR-07.md) | SQLite (WAL) job queue instead of a broker | Accepted (Phase 6) |
| [ADR-08](ADR-08.md) | File-based model registry with a hash-chained audit log | Accepted (Phase 6) |
| [ADR-09](ADR-09.md) | A SHA-locked holdout opened once under pre-registration | Accepted (Phase 0, used in Phase 7) |
| [ADR-10](ADR-10.md) | Pre-registration for every confirmatory analysis | Accepted (Phases 4, 5, 7) |

ADR-01 to ADR-06 are the proposal's (section 5.1); ADR-07 to ADR-10 were added during the build.
