"""FastAPI service.

Env vars:
  MODEL_SOURCE   local (default) | mlflow
  MODEL_DIR      folder with model.joblib + meta.json (local mode), default "models"
  MODEL_NAME     registered model name (mlflow mode), default "telco-churn"
  MODEL_ALIAS    registry alias (mlflow mode), default "champion"
  PREDICTION_DB  sqlite file where requests are logged for drift monitoring
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from churn.api.schemas import BatchRequest, Customer, Prediction

log = logging.getLogger("churn.api")

PREDICTIONS = Counter("churn_predictions_total", "Predictions served", ["label"])
for _label in ("0", "1"):
    PREDICTIONS.labels(
        label=_label
    )  # create both series at 0 so rate()/increase() work from the start

PROBABILITY = Histogram(
    "churn_probability", "Predicted churn probability", buckets=[i / 10 for i in range(11)]
)


@dataclass
class ModelBundle:
    model: Any
    threshold: float
    version: str
    features: list[str] = field(default_factory=list)


def load_bundle() -> ModelBundle:
    source = os.getenv("MODEL_SOURCE", "local")
    if source == "mlflow":
        import mlflow
        from mlflow.tracking import MlflowClient

        name = os.getenv("MODEL_NAME", "telco-churn")
        alias = os.getenv("MODEL_ALIAS", "champion")
        mv = MlflowClient().get_model_version_by_alias(name, alias)
        model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        return ModelBundle(model, float(mv.tags.get("threshold", 0.5)), str(mv.version))

    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    meta = json.loads((model_dir / "meta.json").read_text())
    return ModelBundle(
        joblib.load(model_dir / "model.joblib"),
        float(meta["threshold"]),
        str(meta.get("model_version", "local")),
        meta.get("features", []),
    )


class PredictionStore:
    """Tiny sqlite log of served predictions - the input to drift monitoring."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS predictions ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, model_version TEXT, "
                "features TEXT, probability REAL, label INTEGER)"
            )

    def log(self, rows: list[tuple]) -> None:
        with sqlite3.connect(self.path) as con:
            con.executemany(
                "INSERT INTO predictions (ts, model_version, features, probability, label) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )


state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["bundle"] = load_bundle()
    state["store"] = PredictionStore(os.getenv("PREDICTION_DB", "data/predictions/predictions.db"))
    log.info("Loaded model version %s", state["bundle"].version)
    yield
    state.clear()


app = FastAPI(title="Telco Churn API", version="0.1.0", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


def _predict(customers: list[Customer]) -> list[Prediction]:
    bundle: ModelBundle = state["bundle"]
    records = [c.model_dump() for c in customers]
    df = pd.DataFrame(records)
    if bundle.features:
        df = df.reindex(columns=bundle.features)
    try:
        proba = bundle.model.predict_proba(df)[:, 1]
    except Exception as exc:  # pragma: no cover
        log.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    now = time.time()
    out, rows = [], []
    for rec, p in zip(records, proba, strict=True):
        label = bool(p >= bundle.threshold)
        PREDICTIONS.labels(label=str(int(label))).inc()
        PROBABILITY.observe(float(p))
        rows.append((now, bundle.version, json.dumps(rec), float(p), int(label)))
        out.append(
            Prediction(
                churn_probability=round(float(p), 4),
                churn=label,
                threshold=round(bundle.threshold, 4),
                model_version=bundle.version,
            )
        )
    state["store"].log(rows)
    return out


@app.get("/health")
def health() -> dict[str, str]:
    bundle = state.get("bundle")
    return {
        "status": "ok" if bundle else "loading",
        "model_version": bundle.version if bundle else "",
    }


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    return _predict([customer])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest) -> list[Prediction]:
    return _predict(req.customers)
