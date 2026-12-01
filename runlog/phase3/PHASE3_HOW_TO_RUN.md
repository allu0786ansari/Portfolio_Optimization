# Phase 3 — How to run (Classical optimisers & RL)

This guide covers **Phase 3 only**: walk-forward signals, the optimiser family (mean-variance, robust,
CVaR, risk parity, HRP, Black-Litterman, cardinality-constrained MIQP), the redesigned RL agents, and the
strategy report that answers RQ1 and RQ2. It reuses the Phase 1 data (`data\curated`, `data\features`).

Platform: **Windows 10/11 + VS Code + PowerShell** (Linux/macOS: `make <task>`). Docker is **not** needed.

New in this phase:

| | |
|---|---|
| **Holdout lock** | `config/holdout.json`: everything from **2025-12-01** on is the final holdout. Phase 3 code only sees earlier dates; the file's hash is checked in code, so editing it fails the tests. It is opened once, in Phase 7. |
| **Solver** | SCIP (open source, `pyscipopt`) for the MIQP; installed by `tasks.ps1 install` |
| Replaces | v1 `models/classical/markowitz.py` usage in reports (kept only for the legacy API) and the v1 PPO set-up |

---

## 1. Get the code

```powershell
git checkout main; git pull
git fetch origin
git checkout phase3                    # after the merge: stay on main
git pull
.\tasks.ps1 install                    # adds pyscipopt (SCIP)
```

## 2. Offline checks (~5 min)

```powershell
.\tasks.ps1 check
.\tasks.ps1 phase3-smoke               # ~3 min -> reports\phase3\synthetic\report.md
```

The smoke report must say **Strategy CPCV report with DSR and PBO … PASS**. Synthetic numbers prove the
plumbing only.

## 3. Data (skip if the Phase 1/2 data is present)

```powershell
.\tasks.ps1 data; .\tasks.ps1 curate; .\tasks.ps1 features
```

A fresh download does **not** move the holdout: it is a fixed date.

## 4. Phase 3 report (~45-90 min on a laptop)

```powershell
.\tasks.ps1 phase3-report              # -> reports\phase3\real\report.md + summary.json
```

Per universe (A nifty, B sp500, C global), evaluated **2016-01 → 2025-11** (before the holdout):

* walk-forward rank IC of the signals (Ridge, LightGBM, momentum, ensemble retrained every January);
* the strategy table — Sharpe with CI, PSR, CAGR, volatility, drawdown, turnover, cost drag — for
  1/N, min-variance, risk parity, HRP, MVO (γ = 5, 20), robust MVO, CVaR, Black-Litterman, MIQP (K = 10)
  and the two RL agents (asset allocator, meta-allocator);
* deflated Sharpe, PBO, SPA vs 1/N, CPCV "pick the best";
* **RQ1** — does the best signal-fed optimiser beat 1/N and min-variance (paired monthly Newey-West test)?
* **RQ2** — does the RL allocator beat mean-variance fed with the same signals; does the meta-allocator
  beat the best convex strategy?

Faster variants: `--rl-timesteps 0` (no RL, ~10 min), `--rl-seeds 1`, `--universe A`, `--miqp-time 5`.

VS Code: *Terminal → Run Task → "Phase 3: …"*.

## 5. Outputs

| File | Content |
|---|---|
| `reports\phase3\real\report.md` | the report |
| `reports\phase3\real\summary.json` | every number, incl. paired tests and solver statistics |
| `reports\phase3\real\<universe>\metrics.csv`, `equity.csv` | per-strategy metrics and equity curves |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `The solver SCIP is not installed` | `.\tasks.ps1 install` (pyscipopt is a core dependency now) |
| `HoldoutViolation: ... holdout.json changed` | `config\holdout.json` was edited; restore it with `git checkout config/holdout.json` |
| Very slow | `--rl-timesteps 0` or `--rl-seeds 1`; RL is the expensive part |
| `never 15 eligible names` | curated data missing or too short: run step 3 |
