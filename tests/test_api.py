import json

import joblib
import pytest
from fastapi.testclient import TestClient

from churn.api.schemas import EXAMPLE
from churn.features.build import build_pipeline, split_xy


@pytest.fixture
def client(tmp_path, monkeypatch, raw_df, params):
    X, y = split_xy(raw_df, params)
    pipe = build_pipeline(X, {"n_estimators": 20}).fit(X, y)
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    joblib.dump(pipe, model_dir / "model.joblib")
    meta = {"threshold": 0.5, "model_version": "test", "features": X.columns.tolist()}
    (model_dir / "meta.json").write_text(json.dumps(meta))

    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("PREDICTION_DB", str(tmp_path / "pred.db"))

    from churn.api.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_version"] == "test"


def test_predict(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert isinstance(body["churn"], bool)


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"customers": [EXAMPLE, EXAMPLE]})
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_rejects_invalid_payload(client):
    r = client.post("/predict", json={**EXAMPLE, "senior_citizen": 5})
    assert r.status_code == 422
