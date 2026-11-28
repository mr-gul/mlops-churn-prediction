"""Compare recent served requests against the training data with Evidently (>=0.7 API)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from churn.config import ROOT, load_params
from churn.features.build import split_xy


def load_current(db_path: Path, limit: int) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    with sqlite3.connect(db_path) as con:
        rows = con.execute(
            "SELECT features FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return pd.DataFrame([json.loads(r[0]) for r in rows])


def _drift_share(snapshot_dict: dict) -> float:
    """Pull the share of drifted columns out of the snapshot (defensive across versions)."""
    for m in snapshot_dict.get("metrics", []):
        name = str(m.get("metric_name") or m.get("metric_id") or "")
        value = m.get("value")
        if "DriftedColumnsCount" in name and isinstance(value, dict):
            return float(value.get("share", 0.0))
    return 0.0


def main() -> dict[str, Any]:
    params = load_params()
    mcfg = params["monitoring"]
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    current = load_current(ROOT / mcfg["prediction_db"], mcfg["lookback_rows"])
    if len(current) < mcfg["min_rows"]:
        result = {"drift_detected": False, "reason": f"only {len(current)} rows logged"}
        print(f"[drift] {result}")
        return result

    reference, _ = split_xy(
        pd.read_parquet(ROOT / params["data"]["raw_dir"] / "train.parquet"), params
    )
    cols = [c for c in current.columns if c in reference.columns]

    snapshot = Report([DataDriftPreset()]).run(
        current_data=current[cols], reference_data=reference[cols]
    )
    snapshot.save_html(str(reports / "drift_report.html"))

    share = _drift_share(snapshot.dict())
    result = {
        "drift_detected": share >= mcfg["drift_share_threshold"],
        "drifted_share": round(share, 4),
        "threshold": mcfg["drift_share_threshold"],
        "rows_compared": len(current),
    }
    (reports / "drift.json").write_text(json.dumps(result, indent=2))
    print(f"[drift] {result}")
    return result


if __name__ == "__main__":
    main()
