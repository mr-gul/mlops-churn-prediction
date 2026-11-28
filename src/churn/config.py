"""Shared configuration helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[2]))


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    """Load params.yaml (path can be overridden with PARAMS_PATH)."""
    path = Path(path or os.getenv("PARAMS_PATH", ROOT / "params.yaml"))
    with open(path) as f:
        return yaml.safe_load(f)


def to_snake(name: str) -> str:
    """'Tenure in Months' -> 'tenure_in_months'."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()


def tracking_uri(params: dict[str, Any]) -> str:
    return os.getenv("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])
