# Demo script — 5 minutes (proposal §21: allocation request → router decision → certified result → dashboard and monitoring)

Record on Windows with the Xbox Game Bar (`Win + Alt + R`) or OBS; 1080p, terminal font ≥ 16 pt.
Everything runs locally on synthetic or curated data; no credentials are needed.

## Before recording (not shown)

```powershell
git checkout main; git pull; .\tasks.ps1 install
$env:API_KEY = "demo-key"
.\tasks.ps1 phase6-smoke               # fills reports\phase6\synthetic (Operations page data)
```

Open three terminals side by side: **T1** API, **T2** requests, **T3** dashboard.

## Script

| Time | Screen | Say | Do |
|---|---|---|---|
| 0:00–0:30 | README (GitHub) | "v1 claimed Sharpe 1.4; an audit found look-ahead. v2 rebuilt everything and tested it on a locked holdout opened once." | Scroll the generated Results and Status blocks; point at the provenance hashes. |
| 0:30–1:00 | T1 | "API v2: async jobs, API keys, rate limits, metrics." | `.\tasks.ps1 serve` — wait for `Uvicorn running`. |
| 1:00–2:00 | T2 | "An allocation request: universe B, as of a date. The router picks a solver per problem and certifies the answer." | `curl.exe -s -X POST http://127.0.0.1:8000/v2/allocate -H "X-API-Key: demo-key" -H "Content-Type: application/json" -d '{\"universe\": \"B\", \"wait\": true}'` (needs curated data for B: `.\tasks.ps1 data; .\tasks.ps1 curate`) — show weights, `chosen_solver`, `feasible`, `gap_to_bound`. |
| 2:00–2:45 | T2 | "A discrete problem goes through the job queue." | `POST /v2/optimize` with a P1 problem (`problem_class: P1`, `cardinality: 5`) without `wait` → `202` + job id; `GET /v2/jobs/<id>` → `done`, candidates list, certificate. |
| 2:45–3:15 | T2 | "Every decision is logged." | `GET /v2/router/decisions?limit=3`; `GET /v2/solvers`. |
| 3:15–4:15 | T3 dashboard | "Quantum Lab: the pre-registered benchmark. Router Decisions: what was chosen and why. Operations: paper trading, drift monitors, alerts, promotion log." | `.\tasks.ps1 dashboard`; click pages 5, 6, 7. |
| 4:15–4:45 | browser `http://127.0.0.1:8000/metrics` | "Prometheus metrics; alert rules are unit-tested and drilled." | Show `pfo_optimize_duration_seconds`, `pfo_router_requests_total`, `pfo_router_fallback_total`. |
| 4:45–5:00 | `runlog/phase7/artifacts/real/report.md` | "The holdout result: the pre-registered predictions and what held." | Scroll the predictions table. |

## After recording

Upload the video (YouTube unlisted or GitHub release asset) and link it from the README header.
