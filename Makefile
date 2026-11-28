.PHONY: setup pipeline train mlflow serve up down test lint simulate simulate-drift drift retrain

setup:            ## install everything + git/dvc init
	uv sync --all-extras
	git init -q 2>/dev/null || true
	uv run dvc init -q 2>/dev/null || true

pipeline:         ## ingest -> validate -> train -> evaluate (only changed stages)
	uv run dvc repro

train:
	uv run python -m churn.models.train && uv run python -m churn.models.evaluate

mlflow:           ## MLflow UI on the local sqlite store
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

serve:            ## run the API locally
	uv run uvicorn churn.api.main:app --reload --port 8000

up:               ## api + mlflow + prometheus + grafana
	docker compose up --build -d

down:
	docker compose down

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

simulate:
	uv run python scripts/simulate_traffic.py --n 1000

simulate-drift:
	uv run python scripts/simulate_traffic.py --n 1000 --drift

drift:
	uv run python -m churn.monitoring.drift

retrain:          ## one-off Prefect run of drift-check -> retrain -> gate
	uv run python flows/retrain_flow.py --once
