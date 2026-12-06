"""Stage 4 - evaluate the new version on the test set and gate promotion to @champion."""

from __future__ import annotations

import json
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from churn.config import ROOT, load_params, tracking_uri
from churn.features.build import split_xy
from churn.models.metrics import compute_metrics


def _score(model_uri: str, threshold: float, X, y) -> dict[str, float]:
    model = mlflow.sklearn.load_model(model_uri)
    return compute_metrics(y, model.predict_proba(X)[:, 1], threshold)


def export_champion(client: MlflowClient, name: str) -> None:
    """Write the current @champion to models/ - the folder the Docker image serves.

    Whatever happened in this run (promoted or not), models/ always holds the
    champion, so a non-promoted challenger can never be shipped by accident.
    """
    try:
        champ = client.get_model_version_by_alias(name, "champion")
    except MlflowException:
        print("[evaluate] no @champion yet - models/ left unchanged")
        return
    model = mlflow.sklearn.load_model(f"models:/{name}@champion")

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(model, models_dir / "model.joblib")
    meta = {
        "threshold": float(champ.tags.get("threshold", 0.5)),
        "model_version": str(champ.version),
        "run_id": champ.run_id,
        "features": [str(c) for c in getattr(model, "feature_names_in_", [])],
    }
    (models_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[evaluate] exported {name} v{champ.version} (@champion) -> models/")


def main() -> dict[str, Any]:
    params = load_params()
    ecfg = params["evaluate"]
    name = params["mlflow"]["model_name"]
    metric = ecfg["metric"]

    mlflow.set_tracking_uri(tracking_uri(params))
    client = MlflowClient()

    run_info = json.loads((ROOT / "reports" / "train_run.json").read_text())
    new_version = run_info["model_version"]
    X, y = split_xy(pd.read_parquet(ROOT / params["data"]["raw_dir"] / "test.parquet"), params)

    new_metrics = _score(f"models:/{name}/{new_version}", run_info["threshold"], X, y)
    for k, v in new_metrics.items():
        client.log_metric(run_info["run_id"], f"test_{k}", v)

    champion_metrics = None
    champion_version = None
    try:
        champ = client.get_model_version_by_alias(name, "champion")
        champion_version = champ.version
        if champion_version != new_version:
            champ_thr = float(champ.tags.get("threshold", 0.5))
            champion_metrics = _score(f"models:/{name}/{champion_version}", champ_thr, X, y)
    except MlflowException:
        pass  # no champion yet

    passes_floor = new_metrics[metric] >= ecfg["min_metric"]
    beats_champion = (
        champion_metrics is None
        or new_metrics[metric] - champion_metrics[metric] >= ecfg["min_improvement"]
    )
    promoted = passes_floor and beats_champion
    alias = "champion" if promoted else "challenger"
    client.set_registered_model_alias(name, alias, new_version)

    export_champion(client, name)

    result = {
        "model_version": new_version,
        "promoted": promoted,
        "alias": alias,
        "gate_metric": metric,
        "test_metrics": new_metrics,
        "previous_champion_version": champion_version,
        "previous_champion_metrics": champion_metrics,
    }
    out = ROOT / "reports" / "eval.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
