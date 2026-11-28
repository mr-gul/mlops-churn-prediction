import pytest
from pandera.errors import SchemaErrors

from churn.data.validate import build_schema, check_overlap


def test_valid_data_passes(raw_df):
    build_schema("churn").validate(raw_df, lazy=True)


def test_invalid_contract_fails(raw_df):
    bad = raw_df.copy()
    bad.loc[0, "contract"] = "Lifetime"
    with pytest.raises(SchemaErrors):
        build_schema("churn").validate(bad, lazy=True)


def test_overlap_detected(raw_df):
    issues = check_overlap({"train": raw_df.iloc[:200], "test": raw_df.iloc[150:]})
    assert issues and "overlap" in issues[0]
