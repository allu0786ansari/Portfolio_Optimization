# ADR-05: Everything versioned - with a lighter stack than proposed

*Status:* Accepted with deviation (Phase 1, 6)

## Context

Reproducibility needs versioned data, features, models, instances and environments. The proposal named DVC, Feast and MLflow.

## Decision

Environments: `uv.lock` and pinned Docker images. Data: each download writes `data/raw/_manifest.json` with per-file SHA-256, curated datasets carry quality cards; the optional `data-version` task tracks `data/raw` and `data/curated` with DVC in a local store. Models and promotion: a file registry with a hash-chained audit log (ADR-08); MLflow is kept for experiment tracking. Instances: pre-registrations and per-instance caches are hash-addressed.

## Consequences

Every committed run artifact names the data manifest it used. Deviation: DVC is optional and local (no shared remote, data are re-downloaded and verified against manifests instead), and there is no Feast feature store (features are recomputed deterministically by `pfo-features`) - see `docs/ACCEPTANCE.md`.
