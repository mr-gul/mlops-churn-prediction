"""Stage 2 - validate raw splits with Pandera and check for customer leakage across splits."""

from __future__ import annotations

import json

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from churn.config import ROOT, load_params

CONTRACTS = {"month-to-month", "one year", "two year"}


def build_schema(target: str) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "customer_id": pa.Column(str, unique=True),
            target: pa.Column(int, pa.Check.isin([0, 1])),
            "age": pa.Column(int, pa.Check.in_range(16, 120)),
            "tenure_in_months": pa.Column(int, pa.Check.ge(0)),
            "monthly_charge": pa.Column(float),
            "total_charges": pa.Column(float, pa.Check.ge(0), nullable=True),
            "total_revenue": pa.Column(float, nullable=True),
            "contract": pa.Column(
                str, pa.Check(lambda s: s.str.lower().isin(CONTRACTS), name="valid_contract")
            ),
            "payment_method": pa.Column(str),
            "gender": pa.Column(str),
            "internet_type": pa.Column(str, nullable=True),
            "offer": pa.Column(str, nullable=True),
        },
        strict=False,  # extra columns allowed; we only assert what we rely on
        coerce=True,
    )


def check_overlap(splits: dict[str, pd.DataFrame], id_col: str = "customer_id") -> list[str]:
    """Return messages for any customer appearing in more than one split."""
    issues = []
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            n = len(set(splits[a][id_col]) & set(splits[b][id_col]))
            if n:
                issues.append(f"{n} customers overlap between {a} and {b}")
    return issues


def main() -> None:
    params = load_params()
    raw_dir = ROOT / params["data"]["raw_dir"]
    schema = build_schema(params["data"]["target"])

    splits = {
        name: pd.read_parquet(raw_dir / f"{name}.parquet")
        for name in ("train", "validation", "test")
    }

    report: dict = {"splits": {}, "overlap": check_overlap(splits)}
    failed = bool(report["overlap"])

    for name, df in splits.items():
        try:
            schema.validate(df, lazy=True)
            report["splits"][name] = {"rows": len(df), "passed": True}
        except SchemaErrors as err:
            failed = True
            report["splits"][name] = {
                "rows": len(df),
                "passed": False,
                "failures": err.failure_cases.head(20).astype(str).to_dict(orient="records"),
            }

    report["passed"] = not failed
    out = ROOT / "reports" / "validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    if failed:
        raise SystemExit("[validate] data validation failed - see reports/validation.json")


if __name__ == "__main__":
    main()
