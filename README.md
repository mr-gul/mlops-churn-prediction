# Telco Customer Churn — End-to-End MLOps

Predict customer churn on the [`aai510-group1/telco-customer-churn`](https://huggingface.co/datasets/aai510-group1/telco-customer-churn) dataset, with a production-style lifecycle: versioned data & pipeline, experiment tracking, a model registry with a promotion gate, a containerised API, CI/CD, and drift-triggered retraining.

```mermaid
flowchart LR
  HF[(HF Hub)] --> I[ingest] --> V[validate<br/>Pandera] --> T[train<br/>XGBoost + Optuna] --> E[evaluate<br/>promotion gate]
  T -- log/register --> MLF[(MLflow<br/>tracking + registry)]
  E -- "@champion" --> MLF
  T --> M[models/]
  M --> D[Docker image] --> API[FastAPI /predict]
  API --> DB[(prediction log)] --> DR[Evidently drift] -- drift --> PF[Prefect flow] --> T
  API --> P[Prometheus] --> G[Grafana]
  subgraph DVC pipeline
    I
    V
    T
    E
  end
```

| Concern | Tool |
|---|---|
| Env / packaging | uv, `pyproject.toml` |
| Pipeline & data versioning | DVC (`dvc.yaml`, `params.yaml`) |
| Data validation | Pandera |
| Model | scikit-learn `Pipeline` + XGBoost, Optuna (optional) |
| Tracking & registry | MLflow (aliases `@champion` / `@challenger`) |
| Serving | FastAPI + Pydantic, Docker (multi-stage, non-root) |
| CI/CD | GitHub Actions → GHCR |
| Monitoring | Evidently (data drift), Prometheus + Grafana (service) |
| Orchestration | Prefect (drift → retrain → gate) |

## Project layout

```
├── params.yaml                 # all knobs: features to drop, model params, gate, monitoring
├── dvc.yaml                    # ingest → validate → train → evaluate
├── src/churn/
│   ├── data/ingest.py          # HF Hub → data/raw/{train,validation,test}.parquet
│   ├── data/validate.py        # Pandera schema + cross-split leakage check
│   ├── features/build.py       # leakage drop + ColumnTransformer + XGBClassifier
│   ├── models/train.py         # train, threshold tuning, MLflow log + register
│   ├── models/evaluate.py      # test-set gate → @champion or @challenger
│   ├── api/                    # FastAPI app + Pydantic schemas
│   └── monitoring/drift.py     # Evidently drift report on logged requests
├── flows/retrain_flow.py       # Prefect: drift → retrain → gate
├── scripts/simulate_traffic.py # replay test data (optionally drifted) against the API
├── tests/                      # unit tests (synthetic data, no network)
├── monitoring/                 # Prometheus + Grafana provisioning
├── Dockerfile, docker-compose.yml
└── .github/workflows/          # ci.yml (lint/test/build), cd.yml (train/gate/push)
```

## Quickstart

```bash
# 0. prerequisites: Python 3.11, uv, Docker
make setup            # uv sync + git init + dvc init
git add . && git commit -m "init"

# 1. run the pipeline
make pipeline         # dvc repro
uv run dvc metrics show
make mlflow           # http://localhost:5000 → compare runs, see registry aliases

# 2. experiment: edit params.yaml (e.g. model.tune: true), then
make pipeline && uv run dvc metrics diff

# 3. serve
make serve            # http://localhost:8000/docs
# or the full stack:
make up               # API :8000 | MLflow :5000 | Prometheus :9090 | Grafana :3000 (admin/admin)

# 4. monitor
make simulate         # normal traffic
make simulate-drift   # shifted traffic
make drift            # reports/drift_report.html + reports/drift.json
make retrain          # Prefect one-off run (drift → retrain → gate)
```

Example request:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d "$(uv run python -c 'import json; from churn.api.schemas import EXAMPLE; print(json.dumps(EXAMPLE))')"
```

## Key design decisions

**Target leakage.** These columns are dropped in `params.yaml → features.drop`: `churn_category`, `churn_reason`, `customer_status` (they describe the outcome), `churn_score` (IBM's own model output), and `satisfaction_score` / `cltv` (likely post-hoc). Try re-adding `satisfaction_score` and watch PR-AUC jump — that's leakage, not skill.

**One artifact for train & serve.** Preprocessing lives inside the sklearn `Pipeline`, so the API can't drift from training-time transformations.

**Imbalance & threshold.** `scale_pos_weight = neg/pos`; the decision threshold is tuned for F1 on the validation set and stored as an MLflow model-version tag and in `models/meta.json`.

**Promotion gate.** `evaluate.py` promotes the new version to `@champion` only if its test PR-AUC ≥ `min_metric` **and** beats the current champion by `min_improvement`; otherwise it becomes `@challenger`. CD only builds/pushes an image when the gate passes.

**Two serving modes.** `MODEL_SOURCE=local` (default; model baked into the image — easy to deploy anywhere) or `MODEL_SOURCE=mlflow` (loads `models:/telco-churn@champion` at startup — swap models without rebuilding).

## CI/CD

- **`ci.yml`** (PRs + main): ruff, pytest, Docker build smoke test.
- **`cd.yml`** (main): `dvc repro` → reads the gate result → if promoted, builds and pushes `ghcr.io/<owner>/<repo>:{sha,latest}`.
  - By default CI uses a throwaway sqlite MLflow store, so the "beat the champion" comparison only means something once you point the `MLFLOW_TRACKING_URI` secret at a persistent server (e.g. DagsHub's free hosted MLflow).
  - For a shared DVC cache, add a remote: `dvc remote add -d storage s3://…` (or DagsHub / GDrive) and `dvc push`.

## Deployment options

1. **Hugging Face Spaces (Docker SDK)** — push this repo with the built `models/`; Spaces runs the Dockerfile (port 8000 → set `app_port: 8000` in the Space README header).
2. **Render / Fly.io / Cloud Run** — point at the GHCR image.
3. **Kubernetes (stretch)** — `kind create cluster`, then a Deployment + Service + HPA for the image; later package as a Helm chart.

## Grafana

Datasource is auto-provisioned. Useful panels:
- Request rate: `sum(rate(http_requests_total{handler="/predict/batch"}[1m]))`
- p95 latency: `histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket[5m])) by (le))`
- Positive-prediction rate: `rate(churn_predictions_total{label="1"}[5m]) / rate(churn_predictions_total[5m])`

## Notes

- Evidently's API changed significantly in 0.7; `monitoring/drift.py` targets ≥0.7.
- If you change `features.drop`, update `api/schemas.py` to match the remaining columns.
- On Linux, the `./data/predictions` bind mount must be writable by UID 1000 (`mkdir -p data/predictions && sudo chown 1000 data/predictions`).
