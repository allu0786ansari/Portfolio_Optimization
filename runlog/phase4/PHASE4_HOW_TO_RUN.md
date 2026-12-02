# Phase 4 — How to run (Quantum track)

This guide covers **Phase 4 only**: the portfolio IR compiler (QUBO / HUBO / Ising / CQM), the exact
SCIP baseline, quantum-inspired solvers, gate-model simulators, the optional hardware runs, and the
**pre-registered benchmark** that answers RQ3. It reuses the Phase 1 curated data of the global
universe (`data\curated\global`) when present; otherwise every instance is synthetic.

Platform: **Windows 10/11 + VS Code + PowerShell** (Linux/macOS: `make <task>`). Docker is **not** needed.
No quantum account is needed: hardware runs are optional and only happen when you set your own tokens.

New in this phase:

| | |
|---|---|
| **Pre-registration** | `config/quantum_prereg.json` fixes the instances, solvers, seeds, metrics and hypotheses H1–H4 **before** any result. Its SHA-256 is printed in every report. Do not edit it; a changed file gives a different hash and the run is no longer the registered one. |
| **New extra** | `quantum`: `dimod`, `dwave-samplers` (SA, Tabu), `dwave-system`, `qiskit`, `qiskit-aer`, `qiskit-ibm-runtime`, `simulated-bifurcation`, `torch`. Installed by `tasks.ps1 install`. |
| **Command** | `pfo-phase4` (`.\tasks.ps1 phase4-smoke`, `.\tasks.ps1 phase4-report`) |

---

## 1. Get the code

```powershell
git checkout main; git pull
git fetch origin
git checkout phase4                    # after the merge: stay on main
git pull
.\tasks.ps1 install                    # adds the quantum extra (~300 MB: qiskit, dwave, simulated-bifurcation)
```

## 2. Offline checks (~5 min)

```powershell
.\tasks.ps1 check
.\tasks.ps1 phase4-smoke               # ~2-4 min -> reports\phase4\synthetic\report.md
```

The smoke report must say **Pre-registered benchmark executed, results stored: PASS**. It uses small
synthetic instances and 3 seeds: it proves the plumbing, not the science.

## 3. Data (skip if the Phase 1–3 data is present)

```powershell
.\tasks.ps1 data; .\tasks.ps1 curate
```

Only the global universe C is used. The two instance dates (2019-06-28, 2023-06-30) are before the
locked holdout (2025-12-01); the code refuses any later date.

## 4. Phase 4 benchmark on real instances

Quick version (recommended on a laptop, ~5 min): small sizes, 3 seeds, 15 s SCIP limit.

```powershell
.\tasks.ps1 phase4-report --quick      # -> reports\phase4\real\report.md + summary.json + CSVs
```

Full pre-registered run (30 seeds, SCIP 120 s, all sizes up to N = 250). It is **long** — about
1 hour for P1 + P2 + P4 and several more for P3 (dense quartic co-moment terms) on a 4-core laptop — and
it is **resumable**: every finished instance is cached in `reports\phase4\real\results\`, so you can
stop with Ctrl+C and start the same command again. You can also run it class by class:

```powershell
.\tasks.ps1 phase4-report --classes P1 P2 P4 --run-only     # cache these three classes (~1 h)
.\tasks.ps1 phase4-report --classes P3 --run-only           # the long one
.\tasks.ps1 phase4-report --report-only                     # build the report from the cache
```

`--jobs N` sets the number of worker processes (default: number of cores, at most 8). Each worker
needs up to ~2 GB of RAM on the largest P3 instances; use `--jobs 2` on an 8 GB machine.

The GitHub workflow **Phase 4 - pre-registered quantum benchmark** runs the full version (one job per
class in parallel) and commits the outputs to `runlog\phase4\artifacts\real\`.

VS Code: *Terminal → Run Task → "Phase 4: …"*.

## 5. Optional: real quantum hardware (your accounts, your decision)

Nothing is sent anywhere unless these environment variables are set. Each run stops at the
pre-registered budget (IBM: 60 s per run, 300 s total; D-Wave: 20 runs).

```powershell
$env:QISKIT_IBM_TOKEN = "<your IBM Quantum API key>"     # IBM Quantum Platform, Open plan: 10 min / 28 days
$env:QISKIT_IBM_INSTANCE = "<your instance CRN>"         # optional
$env:DWAVE_API_TOKEN  = "<your D-Wave Leap token>"
.\tasks.ps1 phase4-report --report-only                  # reuses the cached simulator results, adds the hardware stage
```

IBM runs only the P1 instances where the simulator beat random sampling (pre-registered gate).
For the GitHub workflow, add the same names as repository secrets (*Settings → Secrets and variables →
Actions*). Without them, the report lists the hardware cells as "not run: no credentials".

## 6. Outputs

| File | Content |
|---|---|
| `reports\phase4\<run>\report.md` | the report: exit gate, instances, results by class, H1–H4, solver-vs-SA tests, circuit sizes, hardware |
| `reports\phase4\<run>\summary.json` | every number, incl. the pre-registration hash |
| `runs.csv` | one row per solver × instance × seed: time, post-processing time, feasible rate, raw and post-processed objective and gap |
| `per_instance.csv` | medians over seeds, hit probability, TTS99 |
| `instances.csv`, `instances\*.npz` | the instance library (content hashes) and SCIP baselines |
| `penalty_tuning.csv`, `circuits.csv`, `skipped.csv` | penalty grid, transpiled circuit depth / two-qubit gates, cells not applicable (e.g. > 16 qubits) |

How to read it: the **raw gap** (best feasible sample vs the best known value) judges the solver;
classical post-processing is reported separately because it reaches the optimum even from random
samples. Gate-model solvers run on an exact simulator (≤ 16 qubits), so their numbers are an upper bound
for what noisy hardware would do.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named 'dimod'` / `qiskit` | `.\tasks.ps1 install` (the `quantum` extra is new) |
| `TerminatedWorkerError` / out of memory | fewer workers: `--jobs 2` (or `--jobs 1`) |
| Takes hours | expected for the full run; use `--quick`, or `--classes` + `--run-only` and resume later |
| `HoldoutViolation` | an instance date would touch the holdout; the pre-registered dates are fixed — restore `config\quantum_prereg.json` with `git checkout config/quantum_prereg.json` |
| Hardware "not run: no credentials" | expected unless you set the tokens in section 5 |
