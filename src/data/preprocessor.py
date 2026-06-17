"""
Data cleaning, encoding, and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.utils.helpers import load_config, get_logger

logger = get_logger(__name__)


def create_binary_target(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Convert loan_status to a binary label:
      1 = Default / bad loan
      0 = Fully Paid / good loan
    Only rows with clear outcomes are kept (no 'Current' loans).
    """
    target = config["data"]["target_column"]
    positive_labels = config["data"]["positive_labels"]

    # Keep only rows with definitive outcomes
    clear_outcomes = positive_labels + ["Fully Paid"]
    df = df[df[target].isin(clear_outcomes)].copy()

    df["target"] = df[target].isin(positive_labels).astype(int)
    df.drop(columns=[target], inplace=True)

    logger.info(f"Binary target distribution:\n{df['target'].value_counts()}")
    return df


def drop_low_quality_columns(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop explicitly listed columns + high-null columns."""
    drop_cols = config["features"]["drop_columns"]
    existing_drops = [c for c in drop_cols if c in df.columns]
    df.drop(columns=existing_drops, inplace=True)

    # Drop columns with >50% nulls
    null_pct = df.isnull().mean()
    high_null_cols = null_pct[null_pct > 0.5].index.tolist()
    df.drop(columns=high_null_cols, inplace=True)

    logger.info(f"Dropped {len(existing_drops)} configured columns + {len(high_null_cols)} high-null columns.")
    return df


def encode_categoricals(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode low-cardinality categoricals.
    High-cardinality columns are dropped.
    Returns (encoded_df, encoders_dict).
    """
    max_card = config["features"]["max_cardinality"]
    encoders = {}

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c != "target"]

    for col in cat_cols:
        n_unique = df[col].nunique()
        if n_unique > max_card:
            df.drop(columns=[col], inplace=True)
        else:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    logger.info(f"Encoded {len(encoders)} categorical columns.")
    return df, encoders


def impute_missing(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Simple median/mode imputation."""
    num_strategy = config["features"]["numeric_impute_strategy"]
    cat_strategy = config["features"]["categorical_impute_strategy"]

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    if num_strategy == "median":
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    else:
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def split_data(
    df: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y,
    )
    logger.info(
        f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows | "
        f"Positive rate (train): {y_train.mean():.3f}"
    )
    return X_train, X_test, y_train, y_test


def preprocess(config: dict = None):
    """Full preprocessing pipeline — load, clean, encode, split."""
    from src.data.loader import load_raw_data
    if config is None:
        config = load_config()

    df = load_raw_data(config)
    df = create_binary_target(df, config)
    df = drop_low_quality_columns(df, config)
    df = impute_missing(df, config)
    df, encoders = encode_categoricals(df, config)

    X_train, X_test, y_train, y_test = split_data(df, config)
    return X_train, X_test, y_train, y_test, encoders


if __name__ == "__main__":
    cfg = load_config()
    X_train, X_test, y_train, y_test, encoders = preprocess(cfg)
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
