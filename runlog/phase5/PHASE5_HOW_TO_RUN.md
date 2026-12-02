# Phase 5 — How to run (Solver Router)

This guide covers **Phase 5 only**: the Solver Router. It covers:

- the problem IR;
- solver adapters;
- certificates, polish and the safety net;
- the race / learned / pinned policies;
- circuit breakers and budget guards;
- the pre-registered evaluation that answers RQ4;
- the router service (`/v2/optimize`, `/v2/jobs`, `/v2/solvers`, `/v2/leaderboard`).

It reuses the curated global universe (`data\curated\global`) when present; otherwise every instance is synthetic.

Platform: **Windows 10/11 + VS Code + PowerShell** (Linux/macOS: `make <task>`). Nothing new to install —
the `quantum` and `serving` extras from Phase 4 are enough.

| | |
|---|---|
| **Pre-registration** | `config/router_prereg.json` fixes the training / held-out split, the candidate solvers, the utility, the policies and the targets **before** any result. Its SHA-256 is printed in every report. Do not edit it. |
| **Commands** | `pfo-phase5` (`.\tasks.ps1 phase5-smoke`, `.\tasks.ps1 phase5-report`), `pfo-router-serve` (`.\tasks.ps1 router-serve`) |
| **Exit gate** | *Router regret target met on held-out instances*: median regret ≤ 0.5 %, ≥ 95 % of instances within 1 %, zero infeasible answers, lower CPU cost than racing every solver |

---

## 1. Get the code

```powershell
git checkout main; git pull
git fetch origin
git checkout phase5                    # after the merge: stay on main
git pull
.\tasks.ps1 install
```

## 2. Offline checks (~5 min)

```powershell
.\tasks.ps1 check
.\tasks.ps1 phase5-smoke               # ~3 min -> reports\phase5\synthetic\report.md
```

The smoke report must say **Router regret target met on held-out instances: PASS**. It uses 8 training and 4
held-out synthetic instances per class. It proves the plumbing, not the result.

## 3. Data (skip if the Phase 1–4 data is present)

```powershell
.\tasks.ps1 data; .\tasks.ps1 curate
```

## 4. Router evaluation on real instances

Quick version (~3–5 min):

```powershell
.\tasks.ps1 phase5-report --quick      # -> reports\phase5\real\report.md
```

Full pre-registered run (240 training + 120 held-out instances, every candidate solver on each):
**about 15–40 min** with 4–8 cores. It is resumable: each finished instance is cached in
`reports\phase5\real\results\`. Use `--jobs 2` on an 8 GB machine.

```powershell
.\tasks.ps1 phase5-report
```

The GitHub workflow **Phase 5 - Solver Router evaluation** runs the same thing and commits the outputs (including
the trained selector) to `runlog\phase5\artifacts\real\`.

## 5. The router service

```powershell
$env:API_KEY = "choose-a-local-key"
.\tasks.ps1 router-serve               # http://127.0.0.1:8010/docs
```

The service uses the selector trained in section 4. It looks for it in `reports\phase5\real\selector.joblib`, then
`runlog\phase5\artifacts\real\selector.joblib`; set `$env:PFO_ROUTER_SELECTOR` to use another file. Without a
selector, `solver=auto` races every capable solver.

In a second PowerShell window:

```powershell
$h = @{ "X-API-Key" = "choose-a-local-key" }
Invoke-RestMethod http://127.0.0.1:8010/v2/solvers -Headers $h | ConvertTo-Json -Depth 4
# solve a Phase 4 instance by reference (files in runlog\phase4\artifacts\real\instances)
$body = @{ problem_ref = "P1_N20_r0_global_2019-06-28"; solver = "auto"; sla = @{ time_budget_ms = 8000; mode = "learned" } } | ConvertTo-Json
$r = Invoke-RestMethod http://127.0.0.1:8010/v2/optimize -Method Post -Headers $h -Body $body -ContentType "application/json"
$r.result | Select-Object chosen_solver, feasible, objective, gap_to_bound
```

How the service answers:

- A time budget above 10 s returns `202` with a `job_id`. Poll it with `GET /v2/jobs/<job_id>`.
- `solver = "<name>"` pins one solver; see `GET /v2/solvers` for the names.
- `GET /v2/leaderboard` shows the Phase 4 benchmark by class.
- D-Wave adapters appear in `/v2/solvers` with `available: false` until `DWAVE_API_TOKEN` is set.

VS Code: *Terminal → Run Task → "Phase 5: …"*.

## 6. Outputs

| File | Content |
|---|---|
| `report.md`, `summary.json` | exit gate, policies (deployed and raw), by class, per solver, online check, shadow log |
| `matrix.csv` | one row per instance × solver: certified objective (polished and raw), gap, seconds, features |
| `policy_eval_deployed.csv`, `policy_eval_raw.csv` | one row per held-out instance × policy: choice, regret, CPU seconds, latency |
| `online_check.csv` | the real router run end to end on a held-out subset |
| `selector.joblib`, `selector.json` | the trained learned-policy model (quantile GBMs + bootstrap ensemble) and its metadata |

How to read it: *deployed* is what the service returns (certificate + polish + safety net). *Raw* switches polish
and the safety net off, to show how much the choice of solver matters on its own.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `503 Server API_KEY is not configured` | set `$env:API_KEY` in the window that runs `router-serve` |
| `401` | send the same key in the `X-API-Key` header |
| `404 unknown problem_ref` | use a name from `runlog\phase4\artifacts\real\instances` without `.npz`, or send the problem inline |
| `TerminatedWorkerError` / out of memory | `--jobs 2` |
| Report says FAIL | open `report.md`: the failed check is listed in the exit-gate line |
