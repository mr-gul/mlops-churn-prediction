from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn.config import load_params

FLAGS = [
    "under_30", "senior_citizen", "married", "partner", "dependents", "referred_a_friend",
    "phone_service", "multiple_lines", "internet_service", "online_security", "online_backup",
    "device_protection_plan", "premium_tech_support", "streaming_tv", "streaming_movies",
    "streaming_music", "unlimited_data", "paperless_billing",
]  # fmt: skip


def make_raw_df(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Synthetic frame with the same (normalised) columns as the HF dataset."""
    rng = np.random.default_rng(seed)
    choice = lambda xs: rng.choice(np.array(xs, dtype=object), n)  # noqa: E731
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "gender": choice(["Male", "Female"]),
            "age": rng.integers(19, 80, n),
            "number_of_dependents": rng.integers(0, 4, n),
            "number_of_referrals": rng.integers(0, 10, n),
            "tenure_in_months": rng.integers(1, 72, n),
            "offer": choice(["Offer A", "Offer B", "Offer E", None]),
            "avg_monthly_long_distance_charges": rng.uniform(0, 50, n),
            "internet_type": choice(["Fiber Optic", "DSL", "Cable", None]),
            "avg_monthly_gb_download": rng.integers(0, 85, n),
            "contract": choice(["Month-to-Month", "One Year", "Two Year"]),
            "payment_method": choice(["Bank Withdrawal", "Credit Card", "Mailed Check"]),
            "monthly_charge": rng.uniform(18, 120, n),
            "total_refunds": rng.uniform(0, 10, n),
            "total_extra_data_charges": rng.integers(0, 50, n),
            "total_long_distance_charges": rng.uniform(0, 3000, n),
            # leakage / geo columns that must be dropped
            "churn_score": rng.integers(0, 100, n),
            "satisfaction_score": rng.integers(1, 6, n),
            "cltv": rng.integers(2000, 6500, n),
            "customer_status": choice(["Stayed", "Churned", "Joined"]),
            "churn_category": choice(["Competitor", None]),
            "churn_reason": choice(["Price", None]),
            "city": choice(["Los Angeles", "San Diego"]),
            "zip_code": choice(["90001", "92101"]),
            "latitude": rng.uniform(32, 42, n),
            "longitude": rng.uniform(-124, -114, n),
            "lat_long": "34.0, -118.2",
            "country": "United States",
            "state": "California",
            "quarter": "Q3",
            "population": rng.integers(100, 100000, n),
        }
    )
    for f in FLAGS:
        df[f] = rng.integers(0, 2, n)
    df["total_charges"] = df["monthly_charge"] * df["tenure_in_months"]
    df["total_revenue"] = df["total_charges"] + df["total_long_distance_charges"]
    logit = -1 + 1.5 * (df["contract"] == "Month-to-Month") - 0.03 * df["tenure_in_months"]
    df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def params():
    return load_params()


@pytest.fixture
def raw_df():
    return make_raw_df()
