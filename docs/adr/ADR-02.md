# ADR-02: Quantum and long-running solves are asynchronous jobs

*Status:* Accepted (Phase 6)

## Context

QPU queues and large discrete solves take seconds to minutes; holding an HTTP request open would break latency SLOs and tie up server workers.

## Decision

`POST /v2/optimize` answers synchronously only for small or convex problems within the sync budget (or `mode: fast`); otherwise it enqueues a job in a SQLite (WAL) queue and returns `202` with a job id. Pools: `cpu` and `quantum`. Idempotency keys make retries safe; stale running jobs are re-queued.

## Consequences

Classical p99 latency stays at tens of milliseconds while quantum-simulator jobs run in workers. Cost: clients poll `GET /v2/jobs/{id}`. SQLite is a single-host queue (see ADR-07).
