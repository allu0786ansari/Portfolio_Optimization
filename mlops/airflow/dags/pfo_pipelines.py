"""Airflow DAGs for the v2 platform (proposal section 13.1: "DAG tasks enqueue jobs; no ML code in Airflow").

Each task POSTs /v2/pipeline/<name> on the API (an idempotent job, keyed by DAG run) and polls
/v2/jobs/<id> until it finishes; the work runs in the pfo workers.

* pfo_daily            weekdays 22:30 UTC  data -> curate -> paper trading -> drift monitors -> snapshot
* pfo_weekly_retrain   Saturdays 06:00 UTC challengers' backtests -> statistical gate -> registry (shadow / archived)
* pfo_nightly_benchmark daily 02:00 UTC    router evaluation refresh (pfo-phase5 --quick)
* pfo_on_alert_retrain  no schedule         triggered by Alertmanager (PerformanceDrift / PredictionDrift) via the
                                            Airflow REST API; runs the retrain pipeline

Works with Airflow 2.9 (the compose image) and Airflow 3 (operator import paths differ).
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta

import requests
from airflow import DAG

try:  # Airflow 3
    from airflow.providers.standard.operators.python import PythonOperator
except ImportError:  # Airflow 2.x
    from airflow.operators.python import PythonOperator

API = os.getenv("PFO_API_URL", "http://api:8000")
KEY = os.getenv("PFO_API_KEY", "")  # injected from .env; no default secret
TIMEOUTS = {"daily": 3600, "retrain": 3 * 3600, "benchmark": 3600}


def run_pipeline(name: str, **context) -> dict:
    """Enqueue the pipeline (idempotent per DAG run) and wait for the job."""
    if not KEY:
        raise RuntimeError("PFO_API_KEY is not set")
    h = {"X-API-Key": KEY, "Idempotency-Key": f"{context['dag'].dag_id}:{context['run_id']}"}
    r = requests.post(f"{API}/v2/pipeline/{name}", json={"universes": ["A", "B"]}, headers=h, timeout=30)
    r.raise_for_status()
    job_id = r.json()["job_id"]
    t0 = time.time()
    while time.time() - t0 < TIMEOUTS[name]:
        j = requests.get(f"{API}/v2/jobs/{job_id}", headers={"X-API-Key": KEY}, timeout=30).json()
        if j["status"] == "done":
            return {"job_id": job_id, "status": "done"}
        if j["status"] in ("failed", "rejected"):
            raise RuntimeError(f"{name} job {job_id} {j['status']}: {j.get('error')}")
        time.sleep(30)
    raise TimeoutError(f"{name} job {job_id} still running after {TIMEOUTS[name]} s")


DEFAULTS = {"owner": "pfo", "retries": 1, "retry_delay": timedelta(minutes=10), "depends_on_past": False}


def _dag(dag_id: str, schedule: str | None, pipeline: str, doc: str) -> DAG:
    with DAG(dag_id, default_args=DEFAULTS, schedule=schedule, start_date=datetime(2026, 12, 1), catchup=False,
             max_active_runs=1, tags=["pfo", "v2"], doc_md=doc) as dag:
        PythonOperator(task_id=f"enqueue_{pipeline}", python_callable=run_pipeline, op_kwargs={"name": pipeline})
    return dag


pfo_daily = _dag("pfo_daily", "30 22 * * 1-5", "daily", "Data, paper trading, drift monitors.")
pfo_weekly_retrain = _dag("pfo_weekly_retrain", "0 6 * * 6", "retrain", "Challengers through the statistical gate.")
pfo_nightly_benchmark = _dag("pfo_nightly_benchmark", "0 2 * * *", "benchmark", "Router evaluation refresh.")
pfo_on_alert_retrain = _dag("pfo_on_alert_retrain", None, "retrain", "Triggered by Alertmanager on drift alerts.")
