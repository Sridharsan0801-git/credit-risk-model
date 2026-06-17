"""Tests for data loading and validation."""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

# Minimal mock config
MOCK_CONFIG = {
    "paths": {"raw_data": "data/raw/fake.csv"},
    "data": {
        "target_column": "loan_status",
        "positive_labels": ["Charged Off", "Default"],
        "test_size": 0.2,
        "random_state": 42,
        "sample_size": None,
    },
    "features": {
        "drop_columns": ["id", "member_id"],
        "numeric_impute_strategy": "median",
        "categorical_impute_strategy": "most_frequent",
        "max_cardinality": 20,
    },
}


def make_fake_df(n=200):
    np.random.seed(42)
    statuses = ["Fully Paid"] * 140 + ["Charged Off"] * 60
    np.random.shuffle(statuses)
    return pd.DataFrame({
        "loan_status": statuses,
        "loan_amnt": np.random.uniform(1000, 40000, n),
        "annual_inc": np.random.uniform(30000, 200000, n),
        "dti": np.random.uniform(0, 40, n),
        "int_rate": np.random.uniform(5, 30, n),
        "id": range(n),
        "member_id": range(n),
    })


def test_validate_data_passes():
    from src.data.loader import validate_data
    df = make_fake_df()
    validate_data(df, MOCK_CONFIG)  # should not raise


def test_validate_data_missing_target():
    from src.data.loader import validate_data
    df = make_fake_df().drop(columns=["loan_status"])
    with pytest.raises(AssertionError):
        validate_data(df, MOCK_CONFIG)


def test_validate_data_empty():
    from src.data.loader import validate_data
    df = pd.DataFrame(columns=["loan_status"])
    with pytest.raises(AssertionError):
        validate_data(df, MOCK_CONFIG)
