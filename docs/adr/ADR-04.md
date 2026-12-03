# ADR-04: A classical safety net runs alongside every non-deterministic solver

*Status:* Accepted (Phase 5)

## Context

Heuristics and quantum samplers can return infeasible or poor solutions; a production endpoint must always return a feasible answer.

## Decision

The router always solves a fast classical relaxation-and-repair (the safety net) and returns the best certified feasible candidate. A circuit breaker opens on repeated solver failures; a budget guard caps cost.

## Consequences

0 infeasible outputs in Phase 5 and in the Phase 7 holdout instances; the safety net alone already matches the router's regret on the Phase 5 test set, which is reported, not hidden. Cost: a few milliseconds per request.
