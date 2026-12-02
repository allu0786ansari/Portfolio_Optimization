# ADR-10: Pre-registration for every confirmatory analysis

*Status:* Accepted (Phases 4, 5, 7)

## Context

Benchmarks and validations are easy to tune after the fact.

## Decision

`config/quantum_prereg.json`, `config/router_prereg.json`, `config/validation_prereg.json` fix instances, solvers, budgets, metrics, tests and targets before the runs; each report records the file's SHA-256.

## Consequences

Failed predictions are reported as results, not hidden. Cost: deviations must be documented explicitly (each runlog has a deviations section).
