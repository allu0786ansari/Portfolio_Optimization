# Phase 7 — How to run (one-time holdout validation and release)

This guide covers **Phase 7 only**:

- the **pre-registered holdout validation** (`pfo-phase7`), V1–V6;
- the **README generator** (`pfo-readme`);
- the release documents (system design, model card, benchmark report, ADRs, acceptance).

Platform: **Windows 10/11 + VS Code + PowerShell** (Linux/macOS: `make <task>`).

| | |
|---|---|
| **Pre-registration** | `config/validation_prereg.json` (SHA-256 `610cb070d962…`), committed before any code read the holdout. |
| **Holdout** | 2025-12-01 → 2026-11-30 (`config/holdout.json`, SHA-locked since Phase 0). |
| **Exit gate** | The validation ran once against the pre-registration (or is a labelled reproduction), V6 (decisions before the holdout do not depend on holdout data) holds, and every prediction V1–V5 is evaluated and reported. A failed prediction is a result, not a gate failure. |
| **Commands** | `pfo-phase7`, `pfo-readme` |

> [!IMPORTANT]
> **The holdout is opened once, by the GitHub workflow "Phase 7 - one-time holdout validation".** It has already
> run (see `runlog/phase7/artifacts/real/UNLOCK_RECORD.json`). On your machine you run a **reproduction**: the
> same pre-registration on the same kind of data. `pfo-phase7` checks this for you:
> - with the committed unlock record present and the same pre-registration → it runs and labels the run a reproduction;
> - with a different pre-registration → it refuses;
> - with no unlock record (e.g. an old checkout) → it refuses unless `--unlock` is given. **Do not pass `--unlock`.**

---

## 1. Get the code

```powershell
git checkout main; git pull
git fetch origin
git checkout phase7                    # after the merge: stay on main
git pull                               # brings the workflow's results and UNLOCK_RECORD.json
.\tasks.ps1 install
```

## 2. Offline checks (~20 min)

```powershell
.\tasks.ps1 check                      # lint, types, leakage suite (now incl. the Phase 7 system-scale test), tests
.\tasks.ps1 phase7-smoke               # ~10-15 min -> reports\phase7\synthetic\report.md
```

The smoke run uses synthetic data through 2026-11-30 and never writes an unlock record. Its report must say
**… every prediction evaluated: PASS**. On synthetic data some predictions "do not hold" (the synthetic markets
have planted signals) — that is expected; the gate is about integrity and completeness.

Faster variant (what CI runs): `.\tasks.ps1 phase7-smoke --universe A C --jobs 2`.

## 3. Reproduce the holdout validation on real data (~1–2 h)

```powershell
.\tasks.ps1 data; .\tasks.ps1 curate; .\tasks.ps1 features   # fresh download through today
.\tasks.ps1 phase7-report              # -> reports\phase7\real\report.md
```

Expect the header to say **(reproduction of an earlier unlock)**. Your numbers can differ slightly from the
committed ones: Yahoo revises history, the RL agents train on your CPU (PyTorch is not bit-identical across
CPUs), and MIQP runs under a wall-clock limit. Compare the predictions table — the verdicts should match.

Close other heavy programs: the run trains 2 RL agents × 3 seeds × 5 folds per universe and solves ~180 MIQPs
per universe. Add `--jobs 2` on a 4-core laptop.

## 4. README

```powershell
.\tasks.ps1 readme-check               # README matches the committed artifacts?
.\tasks.ps1 readme                     # regenerate the generated blocks (only after artifacts change)
```

Only the blocks between `<!-- BEGIN GENERATED … -->` and `<!-- END GENERATED … -->` are rewritten; everything
else is hand-written. CI fails if the blocks and the artifacts disagree.

## 5. What to report back

1. The last line of `.\tasks.ps1 phase7-smoke`: `acceptance gate PASS`.
2. Optional: the predictions table of your reproduction (`reports\phase7\real\report.md`).

Nothing needs to be pushed: `reports\` is git-ignored, and the official results are the ones the workflow
committed to `runlog\phase7\artifacts\real\`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `no unlock record at …` | `git pull` on `phase7`/`main` to get `runlog/phase7/artifacts/real/UNLOCK_RECORD.json`. |
| `holdout already unlocked … pre-registration differs` | `config/validation_prereg.json` was edited locally — `git checkout config/validation_prereg.json`. |
| `HoldoutViolation: config/holdout.json changed` | `git checkout config/holdout.json` (the lock file must not change, also not its line endings' content). |
| `only N holdout sessions in the data` | the download ended early — rerun `.\tasks.ps1 data` (needs data through 2026-11-30). |
| `README.md is out of date` | run `.\tasks.ps1 readme` and commit `README.md`. |
