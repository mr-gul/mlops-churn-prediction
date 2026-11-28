import numpy as np

from churn.features.build import build_pipeline, split_xy

LEAKY = {"churn_score", "satisfaction_score", "cltv", "customer_status", "churn_reason"}


def test_split_xy_drops_leakage_and_target(raw_df, params):
    X, y = split_xy(raw_df, params)
    assert not LEAKY & set(X.columns)
    assert "churn" not in X.columns
    assert len(X) == len(y)


def test_pipeline_fits_and_predicts_probabilities(raw_df, params):
    X, y = split_xy(raw_df, params)
    pipe = build_pipeline(X, {"n_estimators": 20, "max_depth": 3}).fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_pipeline_handles_unseen_and_missing_categories(raw_df, params):
    X, y = split_xy(raw_df, params)
    pipe = build_pipeline(X, {"n_estimators": 10}).fit(X, y)
    X_new = X.head(3).copy()
    X_new["contract"] = "Three Year"  # unseen
    X_new["internet_type"] = None  # missing
    assert pipe.predict_proba(X_new).shape == (3, 2)
