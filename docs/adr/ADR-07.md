# ADR-07: SQLite (WAL) job queue instead of a broker

*Status:* Accepted (Phase 6)

## Context

The proposal's production layer needs durable jobs; Redis/RabbitMQ add operational weight for a single-host deployment.

## Decision

`pfo.api.jobs.JobStore` on SQLite in WAL mode with atomic claim, idempotency keys, leases and stale re-queue; workers run as separate processes.

## Consequences

Zero extra services; load-tested at 40 rps open-loop with 0 errors. Limitation: single host - moving to Postgres or a broker is a drop-in behind the same interface.
