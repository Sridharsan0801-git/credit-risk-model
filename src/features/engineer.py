"""
Feature engineering and SMOTE oversampling.
"""

import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from src.utils.helpers import load_config, get_logger

logger = get_logger(__name__)


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional derived features from raw LendingClub columns.
    All features are computed safely (avoids division by zero).
    """
    X = X.copy()

    # Debt-to-income ratio bucket (already in data, but we refine it)
    if "dti" in X.columns:
        X["dti_bucket"] = pd.cut(
            X["dti"].clip(0, 60),
            bins=[0, 10, 20, 30, 40, 60],
            labels=[0, 1, 2, 3, 4],
        ).astype(float)

    # Loan-to-income ratio
    if "loan_amnt" in X.columns and "annual_inc" in X.columns:
        X["loan_to_income"] = X["loan_amnt"] / (X["annual_inc"].replace(0, np.nan) + 1)

    # Revolving utilization clipped (already %, can be >100 in raw data)
    if "revol_util" in X.columns:
        X["revol_util_clipped"] = X["revol_util"].clip(0, 100)

    # Credit history length in years (if issue_d and earliest_cr_line available)
    # These may already be encoded as numbers after preprocessing

    logger.info(f"Feature engineering complete. Shape: {X.shape}")
    return X


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE to the training set only.
    Returns oversampled (X_resampled, y_resampled).
    """
    if config is None:
        config = load_config()

    smote_cfg = config["smote"]

    logger.info(f"Before SMOTE — class distribution: {y_train.value_counts().to_dict()}")

    smote = SMOTE(
        sampling_strategy=smote_cfg["sampling_strategy"],
        k_neighbors=smote_cfg["k_neighbors"],
        random_state=smote_cfg["random_state"],
    )

    X_res, y_res = smote.fit_resample(X_train, y_train)

    logger.info(f"After SMOTE  — class distribution: {pd.Series(y_res).value_counts().to_dict()}")

    return pd.DataFrame(X_res, columns=X_train.columns), pd.Series(y_res)


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Fit a StandardScaler on training data and transform both sets.
    Only needed for Logistic Regression; tree models don't require scaling.
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns
    )
    return X_train_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    from src.data.preprocessor import preprocess

    cfg = load_config()
    X_train, X_test, y_train, y_test, _ = preprocess(cfg)
    X_train = engineer_features(X_train)
    X_test = engineer_features(X_test)
    X_res, y_res = apply_smote(X_train, y_train, cfg)
    print(f"Resampled training set: {X_res.shape}")
