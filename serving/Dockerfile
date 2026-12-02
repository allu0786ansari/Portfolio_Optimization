# syntax=docker/dockerfile:1.7
# pfo API v2 + worker image (Phase 6): locked deps, CPU torch, no secrets baked in.
#   docker run ... pfo-api        -> API v2 on :8000 (never trains; ADR-03)
#   docker run ... pfo-worker     -> job worker (separate container, shares the job database volume)
FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
RUN uv venv /opt/venv
ENV PYTHON=/opt/venv/bin/python
COPY pyproject.toml uv.lock README.md ./
COPY scripts/install_deps.sh scripts/
RUN bash scripts/install_deps.sh "serving quantum data"
COPY src/ src/
RUN uv pip install --python /opt/venv/bin/python --no-deps .

FROM python:3.12-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r appuser && useradd -r -g appuser -u 1000 -m appuser
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 \
    PFO_JOB_DB=/var/lib/pfo/jobs.sqlite PFO_REGISTRY=/var/lib/pfo/registry \
    PFO_MONITOR_SNAPSHOT=/var/lib/pfo/monitoring/latest.json PFO_PAPER_DIR=/var/lib/pfo/paper \
    PFO_CURATED=/app/data/curated PYTHONPATH=/app/src
WORKDIR /app
# source tree (pipelines resolve paths from it) + the artifacts the service reads: router selector,
# Phase 4 instance library and leaderboard, operations contract, pre-registrations
COPY src/ src/
COPY config/ config/
COPY runlog/phase4/artifacts/real/summary.json runlog/phase4/artifacts/real/summary.json
COPY runlog/phase4/artifacts/real/instances/ runlog/phase4/artifacts/real/instances/
COPY runlog/phase5/artifacts/real/selector.joblib runlog/phase5/artifacts/real/selector.joblib
RUN mkdir -p /var/lib/pfo /app/data/curated /app/data/raw && chown -R appuser:appuser /var/lib/pfo /app
USER appuser
# Secrets (PFO_API_KEYS / API_KEY, provider tokens) are injected at run time, never copied into the image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1
EXPOSE 8000
CMD ["uvicorn", "pfo.api.app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
