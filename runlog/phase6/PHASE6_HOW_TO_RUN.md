# Phase 6 — How to run (production stack)

This guide covers **Phase 6 only**:

- **API v2:** async jobs, hashed API keys and rate limits, and Prometheus metrics.
- **Job worker:** runs in a separate process.
- **Model registry:** promotion workflow with an audit trail.
- **Paper trading.**
- **Drift monitors and alert rules**, plus the drills that prove them.
- **Load test** against the SLOs.
- **Dashboard pages:** Quantum Lab, Router Decisions, and Operations.
- **Airflow DAGs and the Docker stack.**

Platform: **Windows 10/11 + VS Code + PowerShell** (Linux/macOS: `make <task>`). Docker is only needed for the
full stack in section 6.

| | |
|---|---|
| **Operations contract** | `config/operations.json`: SLOs, alert thresholds, promotion gate, paper-trading set-up. Its SHA-256 is printed in the report. |
| **Exit gate** | *Load test meets SLOs; alert drills pass.* The SLOs are classical `/v2/optimize` p50 < 60 ms and p99 < 250 ms, and job status p99 < 50 ms. Every alert must stay silent on a clean baseline, fire under its fault, and resolve afterwards. |
| **Commands** | `pfo-phase6`, `pfo-api`, `pfo-worker`, `pfo-loadtest`, `pfo-pipeline`, `pfo-api-key` |
| **Retired** | The v1 API (`serving/main.py`, `/predict`, `/retrain/*`) is gone; `serving/Dockerfile` now builds API v2. |

---

## 1. Get the code

```powershell
git checkout main; git pull
git fetch origin
git checkout phase6                    # after the merge: stay on main
git pull
.\tasks.ps1 install
```

## 2. Offline checks (~10 min)

```powershell
.\tasks.ps1 check
.\tasks.ps1 phase6-smoke               # ~5 min -> reports\phase6\synthetic\report.md
```

The smoke report must say **Load test meets SLOs; alert drills pass: PASS**. It runs:

- a paper-trading replay on synthetic data;
- the promotion drill;
- every alert drill;
- a 20 s load test against an API it starts itself.

On Windows, uvicorn runs a single process (Windows cannot share one socket between processes). The load test is
therefore **reported but not gated** in a local Windows run, and the report says so in the exit-gate line. The SLO
gate applies to the Linux staging run: the GitHub workflow and CI's container load test. The alert drills gate
everywhere. Close other heavy programs before running it.

## 3. Phase 6 on real data (~15–25 min)

```powershell
.\tasks.ps1 data; .\tasks.ps1 curate   # skip if the Phase 1-5 data is present
.\tasks.ps1 phase6-report              # -> reports\phase6\real\report.md
```

This replays paper trading over the 12 months before the locked holdout. It covers India (A) and the US (B),
with 4 accounts each. Drift monitors and the promotion workflow run at every rebalance. The report also includes
the alert drills and a 60 s load test. Add `--quick` for a shorter run.

## 4. Run the API v2 yourself

Window 1:

```powershell
$env:API_KEY = "choose-a-local-key"    # development: a clear key; production: PFO_API_KEYS with sha256 digests
.\tasks.ps1 serve                      # http://127.0.0.1:8000/docs  (one embedded job worker)
```

Window 2 (optional, a separate worker process as in production):

```powershell
$env:API_KEY = "choose-a-local-key"; .\tasks.ps1 worker
```

Window 3:

```powershell
$h = @{ "X-API-Key" = "choose-a-local-key" }
Invoke-RestMethod http://127.0.0.1:8000/ready
# certified champion weights for the US universe (needs the curated data)
(Invoke-RestMethod http://127.0.0.1:8000/v2/allocate -Method Post -Headers $h -ContentType "application/json" `
   -Body '{"universe": "B"}').result | Select-Object model, as_of, n_names
# a Phase 4 instance through the router: sync with mode=fast, async (202 + job id) with mode=race
$body = '{"problem_ref": "P1_N20_r0_global_2019-06-28", "sla": {"mode": "race", "time_budget_ms": 30000}}'
$j = Invoke-RestMethod http://127.0.0.1:8000/v2/optimize -Method Post -Headers $h -ContentType "application/json" -Body $body
Invoke-RestMethod "http://127.0.0.1:8000/v2/jobs/$($j.job_id)" -Headers $h
Invoke-RestMethod http://127.0.0.1:8000/v2/registry -Headers $h | ConvertTo-Json -Depth 5
Invoke-WebRequest http://127.0.0.1:8000/metrics | Select-Object -ExpandProperty Content | Select-String pfo_router
.\tasks.ps1 loadtest --url http://127.0.0.1:8000 --duration 30     # SLO check against your running API
```

- Production keys: `.\tasks.ps1 pfo-api-key` is not a task. Run `uv run pfo-api-key` instead. It prints a random
  key and its SHA-256. Put `name:<sha256>` into `PFO_API_KEYS` and keep the key itself secret.
- `Idempotency-Key: <anything>` on `POST /v2/optimize`, `/v2/allocate` and `/v2/pipeline/*` returns the same job
  when the request is repeated.

## 5. Daily pipeline and dashboard

```powershell
.\tasks.ps1 pipeline-daily             # paper trading after the holdout window + drift monitors -> artifacts\monitoring\latest.json
.\tasks.ps1 dashboard                  # Quantum Lab, Router Decisions and Operations pages read runlog\phase4-6 artifacts
```

The Operations page also calls the API for the registry and audit trail. Set `API_URL` and `API_KEY` before
starting the dashboard.

## 6. Full stack in Docker (optional)

```powershell
copy .env.example .env                 # then fill in the keys and passwords
docker compose up --build api worker prometheus grafana dashboard
```

- API: http://localhost:8000
- Prometheus: http://localhost:9090. Alert rules are loaded from `mlops/monitoring/alerts.yml`.
- Grafana: http://localhost:3000. The "pfo v2" dashboard is provisioned automatically.
- Dashboard: http://localhost:8501
- Airflow (`docker compose up airflow-init airflow-webserver airflow-scheduler`) runs the DAGs in
  `mlops/airflow/dags/pfo_pipelines.py`. Each DAG only enqueues `/v2/pipeline/*` jobs.

## 7. Outputs

| File | Content |
|---|---|
| `report.md`, `summary.json` | exit gate, load test, alert drills, gate per challenger, paper replay, RQ5 |
| `loadtest.json` | latency per request type, codes, throughput |
| `paper_nav_<A|B>.csv`, `paper_ledger_<A|B>.sqlite` | daily NAV per account; fills, decisions, events |
| `monitor_observations.csv` | drift monitors and active alerts at every rebalance of the replay |
| `registry_<A|B>/`, `registry_drill_*` | registry state and the hash-chained audit trail |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `503 No API key is configured` | set `$env:API_KEY` (dev) or `PFO_API_KEYS` (digests) in the window that runs the API |
| `429 Rate limit exceeded` | 50 req/s per key by default; set `PFO_RATE_LIMIT_RPS` for load tests |
| Load test misses an SLO locally | other programs compete for CPU; retry with `--server-workers 2`, or check against the GitHub run |
| `503 curated data for universe ... not found` on `/v2/allocate` | `.\tasks.ps1 curate` |
| Report says FAIL | the failing check is listed in the exit-gate line; drills print their evidence in the table |
