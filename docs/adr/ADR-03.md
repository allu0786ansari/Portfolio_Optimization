# ADR-03: Training never runs in the API process

*Status:* Accepted (Phase 6)

## Context

In v1, training inside the serving process froze the API and failed health checks.

## Decision

Trainers and pipelines (`pfo-pipeline`, Airflow DAGs `mlops/airflow/dags/pfo_pipelines.py`) run as separate processes; the API only enqueues pipeline jobs (`POST /v2/pipeline/{name}`) and reads the registry.

## Consequences

Serving latency is independent of training. Cost: one more process type in `docker-compose.yml`.
