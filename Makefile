.PHONY: help setup check mlflow install lint typecheck test leakage leakage-real phase0-smoke phase0-baseline data curate features phase1-smoke phase1-report phase2-smoke phase2-report phase3-smoke phase3-report phase4-smoke phase4-report phase5-smoke phase5-report router-serve phase6-smoke phase6-report phase7-smoke phase7-report readme readme-check figures worker loadtest pipeline-daily data-version train backtest serve dashboard up down logs clean

UV ?= uv
EXTRAS = --extra dev --extra rl --extra ml --extra serving --extra data --extra tsfm --extra quantum --extra dashboard --extra docs
export MLFLOW_DISABLE_AGENT_HINT=1

help:            ## list targets
	@grep -E '^[a-zA-Z0-9_-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

setup:           ## create .env from .env.example if missing
	@test -f .env || (cp .env.example .env && echo "Created .env - set API_KEY")

install:         ## create .venv from uv.lock (all extras)
	$(UV) sync $(EXTRAS)
	$(UV) run pre-commit install

check:           ## lint + typecheck + leakage + test (what CI runs)
	$(UV) run ruff check .
	$(UV) run mypy
	$(UV) run pytest tests/leakage -m leakage -v
	$(UV) run pytest tests --cov

lint:            ## ruff
	$(UV) run ruff check .

typecheck:       ## mypy on src/pfo
	$(UV) run mypy

test:            ## full test suite (synthetic data, no downloads)
	$(UV) run pytest tests --cov

leakage:         ## Phase 0 exit gate on synthetic data
	$(UV) run pytest tests/leakage -m leakage -v
	$(UV) run pfo-leakage-scan --source synthetic

leakage-real:    ## Phase 0 exit gate on downloaded data (run `make data` first)
	$(UV) run pfo-leakage-scan --source v1 --universe both --out reports/phase0/leakage_scan_real.json

phase0-smoke:    ## corrected-baseline pipeline on synthetic data (~3 min)
	$(UV) run pfo-v1-baseline --source synthetic --rl-timesteps 20000 --out reports/phase0/synthetic

phase0-baseline: ## corrected v1 baseline on real data (run `make data` first)
	$(UV) run pfo-v1-baseline --source v1 --universe both --out reports/phase0/real

data:            ## FRESH download: equity pools + benchmarks + FX + macro (deletes old data)
	$(UV) run pfo-download --universe both

curate:          ## Phase 1: curated universes A/B/C in data/curated (run `make data` first)
	$(UV) run pfo-curate --universe A B C

features:        ## Phase 1: materialise versioned feature sets in data/features
	$(UV) run pfo-features --universe A B C

phase1-smoke:    ## Phase 1 report on synthetic data, 4 strategies (~1 min)
	$(UV) run pfo-phase1 --source synthetic --quick --out reports/phase1/synthetic

phase1-report:   ## Phase 1 report on real curated data (~2-5 min)
	$(UV) run pfo-phase1 --source curated --out reports/phase1/real

phase2-smoke:    ## Phase 2 report on synthetic data, quick settings (~1-2 min)
	$(UV) run pfo-phase2 --source synthetic --quick --out reports/phase2/synthetic

phase2-report:   ## Phase 2 report on real curated data incl. Chronos zero-shot (~15-40 min)
	$(UV) run pfo-phase2 --source curated --tsfm amazon/chronos-bolt-small --out reports/phase2/real

phase3-smoke:    ## Phase 3 report on synthetic data (one universe, quick RL) (~3 min)
	$(UV) run pfo-phase3 --source synthetic --quick --universe A --out reports/phase3/synthetic

phase3-report:   ## Phase 3 report on real curated data (~45-90 min)
	$(UV) run pfo-phase3 --source curated --out reports/phase3/real

phase4-smoke:    ## Phase 4 quantum benchmark, small sizes, 3 seeds, synthetic instances (~2-4 min)
	$(UV) run pfo-phase4 --source synthetic --quick --out reports/phase4/synthetic

phase4-report:   ## Phase 4 pre-registered benchmark on real instances (full: hours; resumable; --quick ~5 min)
	$(UV) run pfo-phase4 --source curated --out reports/phase4/real

phase5-smoke:    ## Phase 5 Solver Router evaluation on synthetic instances, quick (~3 min)
	$(UV) run pfo-phase5 --source synthetic --quick --out reports/phase5/synthetic

phase5-report:   ## Phase 5 pre-registered router evaluation on real instances (~15-40 min, resumable)
	$(UV) run pfo-phase5 --source curated --out reports/phase5/real

router-serve:    ## Solver Router service on http://127.0.0.1:8010 (needs API_KEY)
	$(UV) run pfo-router-serve

data-version:    ## optional: DVC-version data/raw + data/curated in ../pfo-dvc-store
	test -d .dvc || $(UV) run dvc init
	$(UV) run dvc remote add --default --force localstore ../pfo-dvc-store
	$(UV) run dvc add data/raw data/curated
	$(UV) run dvc push

train:           ## train PPO + SAC (needs MLflow at $$MLFLOW_TRACKING_URI)
	$(UV) run python -m models.rl_agent.train_agent --algo ppo
	$(UV) run python -m models.rl_agent.train_agent --algo sac

backtest: phase0-baseline

serve:           ## API v2 on http://127.0.0.1:8000 with one embedded job worker (needs API_KEY)
	PFO_EMBEDDED_WORKERS=1 $(UV) run pfo-api

worker:          ## job worker (separate process; pool cpu)
	$(UV) run pfo-worker --pool cpu

phase6-smoke:    ## Phase 6 load test + alert drills + paper replay on synthetic data (~6 min)
	$(UV) run pfo-phase6 --source synthetic --quick --out reports/phase6/synthetic

phase6-report:   ## Phase 6 on real curated data (A, B) (~15-25 min)
	$(UV) run pfo-phase6 --source curated --out reports/phase6/real

phase7-smoke:    ## Phase 7 validation pipeline on synthetic data (no unlock) (~15 min)
	$(UV) run pfo-phase7 --source synthetic --quick --out reports/phase7/synthetic

phase7-report:   ## reproduce the one-time holdout validation (needs the committed unlock record) (~1-2 h)
	$(UV) run pfo-phase7 --source curated --out reports/phase7/real

readme:          ## regenerate the README results blocks from runlog artifacts
	$(UV) run pfo-readme

readme-check:    ## fail if README.md is out of date with the artifacts
	$(UV) run pfo-readme --check

figures:         ## redraw docs/figures/*.png from the committed run artifacts
	$(UV) run pfo-figures

loadtest:        ## load test of a local API v2 against the SLOs
	$(UV) run pfo-loadtest

pipeline-daily:  ## daily pipeline without data refresh (paper trading, drift monitors, snapshot)
	$(UV) run pfo-pipeline daily --no-refresh

dashboard:
	$(UV) run streamlit run dashboard/app.py

mlflow:          ## start only the MLflow server container
	docker compose up -d --build mlflow

up:
	docker compose up --build

down:
	docker compose down

logs:
	docker compose logs -f

clean:
	docker compose down -v
