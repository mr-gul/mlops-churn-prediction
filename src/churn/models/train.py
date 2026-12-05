"""Stage 3 - train (optionally tune), log to MLflow, register a new model version."""

from __future__ import annotations

import json
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score

from churn.config import ROOT, load_params, tracking_uri
from churn.features.build import build_pipeline, split_xy
from churn.models.metrics import best_threshold, compute_metrics


def tune(X_tr, y_tr, X_val, y_val, spw: float, seed: int, n_trials: int) -> dict[str, Any]:
    import optuna

    def objective(trial: optuna.Trial) -> float:
        mp = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        pipe = build_pipeline(X_tr, mp, spw, seed).fit(X_tr, y_tr)
        return average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    mlflow.log_metric("optuna_best_val_pr_auc", study.best_value)
    return study.best_params


def main() -> dict[str, Any]:
    params = load_params()
    raw_dir = ROOT / params["data"]["raw_dir"]
    X_tr, y_tr = split_xy(pd.read_parquet(raw_dir / "train.parquet"), params)
    X_val, y_val = split_xy(pd.read_parquet(raw_dir / "validation.parquet"), params)

    mcfg = params["model"]
    seed = mcfg["seed"]
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    model_params = dict(mcfg["params"])
    model_name = params["mlflow"]["model_name"]

    mlflow.set_tracking_uri(tracking_uri(params))
    mlflow.set_experiment(params["mlflow"]["experiment"])

    with mlflow.start_run() as run:
        if mcfg.get("tune"):
            model_params.update(tune(X_tr, y_tr, X_val, y_val, spw, seed, mcfg["n_trials"]))

        pipe = build_pipeline(X_tr, model_params, spw, seed).fit(X_tr, y_tr)
        val_proba = pipe.predict_proba(X_val)[:, 1]
        threshold = best_threshold(y_val, val_proba)
        val_metrics = compute_metrics(y_val, val_proba, threshold)

        mlflow.log_params(
            {
                **model_params,
                "scale_pos_weight": round(spw, 4),
                "threshold": round(threshold, 4),
                "n_features_raw": X_tr.shape[1],
                "tuned": bool(mcfg.get("tune")),
            }
        )
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_dict({"features": X_tr.columns.tolist()}, "features.json")

        try:
            signature = infer_signature(X_val, val_proba)
        except Exception:  # signature is nice-to-have, never block training on it
            signature = None

        info = mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=signature,
            input_example=X_val.head(3),
            registered_model_name=model_name,
            skops_trusted_types=[
                "churn.features.build.coerce_types",
                "numpy.dtype",
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
        version = str(info.registered_model_version)
        MlflowClient().set_model_version_tag(model_name, version, "threshold", str(threshold))

    # Local copy for DVC + the Docker image (no MLflow server needed at serve time).
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(pipe, models_dir / "model.joblib")
    meta = {
        "threshold": threshold,
        "model_version": version,
        "run_id": run.info.run_id,
        "features": X_tr.columns.tolist(),
        "val_metrics": val_metrics,
    }
    (models_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "train_metrics.json").write_text(json.dumps(val_metrics, indent=2))
    run_info = {"run_id": run.info.run_id, "model_version": version, "threshold": threshold}
    (reports / "train_run.json").write_text(json.dumps(run_info, indent=2))

    print(f"[train] registered {model_name} v{version} | val metrics: {val_metrics}")
    return run_info


if __name__ == "__main__":
    main()
