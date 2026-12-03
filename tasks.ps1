<#
.SYNOPSIS
  Windows task runner — the PowerShell equivalent of the Makefile.

.DESCRIPTION
  Run from the repository root in a VS Code terminal (PowerShell):
      .\tasks.ps1 help
      .\tasks.ps1 install
      .\tasks.ps1 check          # lint + typecheck + leakage gate + tests
  Or use VS Code: Terminal > Run Task... (the tasks call this script).

  If PowerShell blocks the script ("running scripts is disabled"), run once:
      Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
  or call it as:  powershell -ExecutionPolicy Bypass -File .\tasks.ps1 <task>

  Works with Windows PowerShell 5.1 and PowerShell 7+.
#>
param(
    [Parameter(Position = 0)] [string] $Task = "help",
    [Parameter(Position = 1, ValueFromRemainingArguments = $true)] [string[]] $Rest
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
$env:PYTHONUTF8 = "1"                  # UTF-8 everywhere (Windows default is cp1252)
$env:PYTHONIOENCODING = "utf-8"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$Extras = @("--extra", "dev", "--extra", "rl", "--extra", "ml", "--extra", "serving", "--extra", "data", "--extra", "tsfm", "--extra", "quantum", "--extra", "dashboard", "--extra", "docs")

function Invoke-Step([string] $Exe, [string[]] $Arguments) {
    Write-Host ">> $Exe $($Arguments -join ' ')" -ForegroundColor Cyan
    # Resolve to the executable explicitly: PowerShell would otherwise prefer a
    # function or alias with the same name (case-insensitive).
    $app = Get-Command $Exe -CommandType Application -ErrorAction Stop | Select-Object -First 1
    # Windows PowerShell 5.1 can turn a native tool's stderr (uv/pytest progress) into
    # terminating errors under "Stop"; rely on the exit code instead.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $app.Source @Arguments
    $ErrorActionPreference = $previous
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED (exit $LASTEXITCODE): $Exe $($Arguments -join ' ')" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

function Invoke-Uv([string[]] $Arguments) { Invoke-Step "uv" $Arguments }
function Invoke-UvRun([string[]] $Arguments) { Invoke-Step "uv" (@("run") + $Arguments) }

# Extra command-line arguments forwarded to some tasks (never contains $null entries).
$Extra = @($Rest | Where-Object { $_ -ne $null -and $_ -ne "" })

function Assert-Uv {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "uv is not installed. Install it with:" -ForegroundColor Yellow
        Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
        Write-Host "then open a NEW terminal and re-run this task."
        exit 1
    }
}

$Tasks = [ordered]@{
    "help"            = "list tasks"
    "setup"           = "check uv, create .env from .env.example if missing"
    "install"         = "create .venv from uv.lock (all extras) + pre-commit hooks"
    "lint"            = "ruff"
    "typecheck"       = "mypy on src/pfo"
    "test"            = "full test suite with coverage (synthetic data, no downloads)"
    "leakage"         = "Phase 0 exit gate on synthetic data"
    "check"           = "lint + typecheck + leakage + test (what CI runs)"
    "leakage-real"    = "Phase 0 exit gate on downloaded data (run 'data' first)"
    "phase0-smoke"    = "corrected-baseline pipeline on synthetic data (~3 min)"
    "phase0-baseline" = "corrected v1 baseline on real data (run 'data' first)"
    "data"            = "FRESH download: equity pools + benchmarks + FX + macro (deletes old data, writes _manifest.json)"
    "curate"          = "Phase 1: build curated universes A/B/C in data/curated (run 'data' first)"
    "features"        = "Phase 1: materialise the versioned feature sets in data/features (run 'curate' first)"
    "phase1-smoke"    = "Phase 1 report on synthetic data, 4 strategies (~1 min)"
    "phase1-report"   = "Phase 1 report on real curated data: exit gate, backtests, PBO/DSR/SPA/CPCV (~2-5 min)"
    "data-version"    = "optional: version data/raw + data/curated with DVC in a local remote (..\pfo-dvc-store)"
    "phase2-smoke"    = "Phase 2 report on synthetic data, quick settings (~1-2 min)"
    "phase2-report"   = "Phase 2 report on real curated data incl. Chronos zero-shot (~15-40 min; --tsfm none skips it)"
    "phase3-smoke"    = "Phase 3 report on synthetic data (one universe, quick RL) (~3 min)"
    "phase3-report"   = "Phase 3 report on real curated data: optimisers, MIQP, RL, RQ1/RQ2 (~45-90 min; --rl-timesteps 0 skips RL)"
    "phase4-smoke"    = "Phase 4 quantum benchmark on synthetic instances, small sizes, 3 seeds (~2-4 min)"
    "phase4-report"   = "Phase 4 pre-registered benchmark on real instances (full run: hours, resumable; add --quick for ~5 min)"
    "phase5-smoke"    = "Phase 5 Solver Router evaluation on synthetic instances, quick (~3 min)"
    "phase5-report"   = "Phase 5 pre-registered router evaluation on real instances (~15-40 min, resumable; --quick ~3 min)"
    "router-serve"    = "Solver Router service on http://127.0.0.1:8010 (set `$env:API_KEY first)"
    "train"           = "train PPO + SAC (needs MLflow at MLFLOW_TRACKING_URI)"
    "serve"           = "API v2 on http://127.0.0.1:8000 with one embedded job worker (set `$env:API_KEY first)"
    "worker"          = "job worker (separate process, pool cpu)"
    "phase6-smoke"    = "Phase 6 load test + alert drills + paper replay on synthetic data (~6 min)"
    "phase6-report"   = "Phase 6 on real curated data (A, B): load test, drills, paper replay, promotion (~15-25 min)"
    "phase7-smoke"    = "Phase 7 validation pipeline on synthetic data, no holdout unlock (~15 min)"
    "phase7-report"   = "reproduce the one-time holdout validation on real data (needs the committed unlock record; ~1-2 h)"
    "readme"          = "regenerate the README results blocks from runlog artifacts"
    "readme-check"    = "fail if README.md is out of date with the artifacts"
    "figures"         = "redraw docs/figures/*.png from the committed run artifacts"
    "loadtest"        = "load test of a local API v2 against the SLOs"
    "pipeline-daily"  = "daily pipeline without data refresh: paper trading, drift monitors, snapshot"
    "dashboard"       = "run the Streamlit dashboard on http://localhost:8501"
    "mlflow"          = "start only the MLflow server container (Docker Desktop)"
    "up"              = "docker compose up --build (Docker Desktop)"
    "down"            = "docker compose down"
    "logs"            = "docker compose logs -f"
    "clean"           = "docker compose down -v"
}

if (-not $Tasks.Contains($Task)) {
    Write-Host "Unknown task '$Task'." -ForegroundColor Red
    $Task = "help"
}
if ($Task -notin @("help", "up", "down", "logs", "clean", "mlflow")) { Assert-Uv }

switch ($Task) {
    "help" {
        Write-Host "Usage: .\tasks.ps1 <task> [extra args]`n"
        foreach ($k in $Tasks.Keys) { Write-Host ("  {0,-16} {1}" -f $k, $Tasks[$k]) }
    }
    "setup" {
        if (-not (Test-Path ".env")) {
            Copy-Item ".env.example" ".env"
            Write-Host "Created .env from .env.example - edit it and set API_KEY." -ForegroundColor Yellow
        } else { Write-Host ".env already exists." }
        Invoke-Step "uv" @("--version")
    }
    "install" {
        Invoke-Uv (@("sync") + $Extras)
        Invoke-UvRun @("pre-commit", "install")
    }
    "lint"      { Invoke-UvRun @("ruff", "check", ".") }
    "typecheck" { Invoke-UvRun @("mypy") }
    "test"      { Invoke-UvRun (@("pytest", "tests", "--cov") + $Extra) }
    "leakage" {
        Invoke-UvRun @("pytest", "tests/leakage", "-m", "leakage", "-v")
        Invoke-UvRun @("pfo-leakage-scan", "--source", "synthetic")
    }
    "check" {
        Invoke-UvRun @("ruff", "check", ".")
        Invoke-UvRun @("mypy")
        Invoke-UvRun @("pytest", "tests/leakage", "-m", "leakage", "-v")
        Invoke-UvRun @("pytest", "tests", "--cov")
    }
    "leakage-real" {
        Invoke-UvRun @("pfo-leakage-scan", "--source", "v1", "--universe", "both", "--out", "reports/phase0/leakage_scan_real.json")
    }
    "phase0-smoke" {
        Invoke-UvRun (@("pfo-v1-baseline", "--source", "synthetic", "--rl-timesteps", "20000", "--out", "reports/phase0/synthetic") + $Extra)
    }
    "phase0-baseline" {
        Invoke-UvRun (@("pfo-v1-baseline", "--source", "v1", "--universe", "both", "--out", "reports/phase0/real") + $Extra)
    }
    "data" { Invoke-UvRun (@("pfo-download", "--universe", "both") + $Extra) }
    "curate" { Invoke-UvRun (@("pfo-curate", "--universe", "A", "B", "C") + $Extra) }
    "features" { Invoke-UvRun (@("pfo-features", "--universe", "A", "B", "C") + $Extra) }
    "phase1-smoke" {
        Invoke-UvRun (@("pfo-phase1", "--source", "synthetic", "--quick", "--out", "reports/phase1/synthetic") + $Extra)
    }
    "phase1-report" {
        Invoke-UvRun (@("pfo-phase1", "--source", "curated", "--out", "reports/phase1/real") + $Extra)
    }
    "phase2-smoke" {
        Invoke-UvRun (@("pfo-phase2", "--source", "synthetic", "--quick", "--out", "reports/phase2/synthetic") + $Extra)
    }
    "phase2-report" {
        Invoke-UvRun (@("pfo-phase2", "--source", "curated", "--tsfm", "amazon/chronos-bolt-small", "--out", "reports/phase2/real") + $Extra)
    }
    "phase3-smoke" {
        Invoke-UvRun (@("pfo-phase3", "--source", "synthetic", "--quick", "--universe", "A", "--out", "reports/phase3/synthetic") + $Extra)
    }
    "phase3-report" {
        Invoke-UvRun (@("pfo-phase3", "--source", "curated", "--out", "reports/phase3/real") + $Extra)
    }
    "phase4-smoke" {
        Invoke-UvRun (@("pfo-phase4", "--source", "synthetic", "--quick", "--out", "reports/phase4/synthetic") + $Extra)
    }
    "phase4-report" {
        Invoke-UvRun (@("pfo-phase4", "--source", "curated", "--out", "reports/phase4/real") + $Extra)
    }
    "phase5-smoke" {
        Invoke-UvRun (@("pfo-phase5", "--source", "synthetic", "--quick", "--out", "reports/phase5/synthetic") + $Extra)
    }
    "phase5-report" {
        Invoke-UvRun (@("pfo-phase5", "--source", "curated", "--out", "reports/phase5/real") + $Extra)
    }
    "router-serve" {
        Invoke-UvRun (@("pfo-router-serve") + $Extra)
    }
    "data-version" {
        if (-not (Test-Path ".dvc")) { Invoke-UvRun @("dvc", "init") }
        $store = Join-Path (Split-Path -Parent (Get-Location)) "pfo-dvc-store"
        Invoke-UvRun @("dvc", "remote", "add", "--default", "--force", "localstore", $store)
        Invoke-UvRun @("dvc", "add", "data/raw", "data/curated")
        Invoke-UvRun @("dvc", "push")
        Write-Host "Data versioned. Commit the .dvc files: git add data/raw.dvc data/curated.dvc .dvc/config" -ForegroundColor Green
    }
    "train" {
        Invoke-UvRun @("python", "-m", "models.rl_agent.train_agent", "--algo", "ppo")
        Invoke-UvRun @("python", "-m", "models.rl_agent.train_agent", "--algo", "sac")
    }
    "serve"     { $env:PFO_EMBEDDED_WORKERS = "1"; Invoke-UvRun (@("pfo-api") + $Extra) }
    "worker"    { Invoke-UvRun (@("pfo-worker", "--pool", "cpu") + $Extra) }
    "phase6-smoke" {
        Invoke-UvRun (@("pfo-phase6", "--source", "synthetic", "--quick", "--out", "reports/phase6/synthetic") + $Extra)
    }
    "phase6-report" {
        Invoke-UvRun (@("pfo-phase6", "--source", "curated", "--out", "reports/phase6/real") + $Extra)
    }
    "phase7-smoke" {
        Invoke-UvRun (@("pfo-phase7", "--source", "synthetic", "--quick", "--out", "reports/phase7/synthetic") + $Extra)
    }
    "phase7-report" {
        # reproduction of the one-time holdout validation; needs the committed runlog/phase7/artifacts/real/UNLOCK_RECORD.json
        Invoke-UvRun (@("pfo-phase7", "--source", "curated", "--out", "reports/phase7/real") + $Extra)
    }
    "readme"       { Invoke-UvRun (@("pfo-readme") + $Extra) }
    "figures"      { Invoke-UvRun (@("pfo-figures") + $Extra) }
    "readme-check" { Invoke-UvRun @("pfo-readme", "--check") }
    "loadtest"  { Invoke-UvRun (@("pfo-loadtest") + $Extra) }
    "pipeline-daily" { Invoke-UvRun (@("pfo-pipeline", "daily", "--no-refresh") + $Extra) }
    "dashboard" { Invoke-UvRun @("streamlit", "run", "dashboard/app.py") }
    "mlflow"    { Invoke-Step "docker" @("compose", "up", "-d", "--build", "mlflow") }
    "up"        { Invoke-Step "docker" @("compose", "up", "--build") }
    "down"      { Invoke-Step "docker" @("compose", "down") }
    "logs"      { Invoke-Step "docker" @("compose", "logs", "-f") }
    "clean"     { Invoke-Step "docker" @("compose", "down", "-v") }
}
