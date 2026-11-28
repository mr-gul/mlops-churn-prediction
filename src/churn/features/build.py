"""Feature engineering: one sklearn Pipeline shared by training and serving."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def split_xy(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series | None]:
    """Drop leakage/ID columns and separate the target."""
    target = params["data"]["target"]
    drop = [c for c in params["features"]["drop"] if c in df.columns]
    X = df.drop(columns=[*drop, target], errors="ignore")
    y = df[target].astype(int) if target in df.columns else None
    return X, y


def coerce_types(X: pd.DataFrame) -> pd.DataFrame:
    """Make pd.NA / None in text columns a plain np.nan so sklearn imputers handle them."""
    X = X.copy()
    for col in X.columns:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(int)
        elif pd.api.types.is_object_dtype(X[col]) or pd.api.types.is_string_dtype(X[col]):
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return X


def build_pipeline(
    X: pd.DataFrame,
    model_params: dict[str, Any],
    scale_pos_weight: float = 1.0,
    seed: int = 42,
) -> Pipeline:
    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        [("num", numeric, num_cols), ("cat", categorical, cat_cols)], remainder="drop"
    )
    clf = XGBClassifier(
        **model_params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline(
        [("coerce", FunctionTransformer(coerce_types)), ("pre", preprocessor), ("clf", clf)]
    )
