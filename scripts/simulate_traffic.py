"""Replay test customers against the API, optionally with synthetic drift.

  python scripts/simulate_traffic.py --url http://localhost:8000 --n 1000
  python scripts/simulate_traffic.py --drift   # more month-to-month, pricier, newer customers
"""

from __future__ import annotations

import argparse
import json

import httpx
import numpy as np
import pandas as pd

from churn.config import ROOT, load_params
from churn.features.build import split_xy


def apply_drift(X: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = X.copy()
    X["monthly_charge"] = X["monthly_charge"] * 1.4
    X["tenure_in_months"] = (X["tenure_in_months"] * 0.4).round().astype(int)
    mask = rng.random(len(X)) < 0.8
    X.loc[mask, "contract"] = "Month-to-Month"
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()

    params = load_params()
    X, _ = split_xy(pd.read_parquet(ROOT / params["data"]["raw_dir"] / "test.parquet"), params)
    X = X.sample(n=args.n, replace=len(X) < args.n, random_state=0)
    if args.drift:
        X = apply_drift(X)

    records = json.loads(X.to_json(orient="records"))  # NaN -> null, numpy -> native
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for i in range(0, len(records), args.batch):
            r = client.post("/predict/batch", json={"customers": records[i : i + args.batch]})
            r.raise_for_status()
    print(f"Sent {len(records)} requests (drift={args.drift}) to {args.url}")


if __name__ == "__main__":
    main()
