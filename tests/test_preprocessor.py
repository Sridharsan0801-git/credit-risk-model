"""Tests for preprocessing steps."""

import pytest
import pandas as pd
import numpy as np

MOCK_CONFIG = {
    "data": {
        "target_column": "loan_status",
        "positive_labels": ["Charged Off", "Default"],
        "test_size": 0.2,
        "random_state": 42,
        "sample_size": None,
    },
    "features": {
        "drop_columns": ["id"],
        "numeric_impute_strategy": "median",
        "categorical_impute_strategy": "most_frequent",
        "max_cardinality": 5,
    },
}


def make_raw_df(n=300):
    np.random.seed(0)
    statuses = ["Fully Paid"] * 200 + ["Charged Off"] * 100
    np.random.shuffle(statuses)
    return pd.DataFrame({
        "loan_status": statuses,
        "loan_amnt": np.random.uniform(1000, 40000, n),
        "annual_inc": np.random.uniform(30000, 200000, n),
        "dti": np.random.uniform(0, 40, n),
        "grade": np.random.choice(["A", "B", "C", "D"], n),
        "id": range(n),
    })


def test_binary_target_values():
    from src.data.preprocessor import create_binary_target
    df = make_raw_df()
    df = create_binary_target(df, MOCK_CONFIG)
    assert set(df["target"].unique()).issubset({0, 1})
    assert "loan_status" not in df.columns


def test_binary_target_removes_current():
    from src.data.preprocessor import create_binary_target
    df = make_raw_df()
    df.loc[0, "loan_status"] = "Current"  # ambiguous — should be dropped
    df = create_binary_target(df, MOCK_CONFIG)
    assert len(df) < 300


def test_drop_low_quality_columns():
    from src.data.preprocessor import drop_low_quality_columns, create_binary_target
    df = make_raw_df()
    df = create_binary_target(df, MOCK_CONFIG)
    # Add a high-null column
    df["mostly_null"] = np.nan
    df = drop_low_quality_columns(df, MOCK_CONFIG)
    assert "mostly_null" not in df.columns
    assert "id" not in df.columns


def test_split_preserves_ratio():
    from src.data.preprocessor import create_binary_target, split_data, impute_missing, encode_categoricals, drop_low_quality_columns
    df = make_raw_df()
    df = create_binary_target(df, MOCK_CONFIG)
    df = drop_low_quality_columns(df, MOCK_CONFIG)
    df = impute_missing(df, MOCK_CONFIG)
    df, _ = encode_categoricals(df, MOCK_CONFIG)
    X_train, X_test, y_train, y_test = split_data(df, MOCK_CONFIG)

    overall_rate = (pd.concat([y_train, y_test]) == 1).mean()
    train_rate = (y_train == 1).mean()
    assert abs(train_rate - overall_rate) < 0.02  # stratification check
