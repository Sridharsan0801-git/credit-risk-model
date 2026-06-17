"""Tests for model training and evaluation."""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

MOCK_CONFIG = {
    "data": {"random_state": 42},
    "paths": {"reports": "/tmp/test_reports/"},
    "smote": {"sampling_strategy": "auto", "k_neighbors": 3, "random_state": 42},
    "models": {
        "logistic_regression": {"C": 1.0, "max_iter": 200, "random_state": 42},
        "decision_tree": {"max_depth": 3, "random_state": 42},
        "random_forest": {"n_estimators": 10, "max_depth": 3, "n_jobs": 1, "random_state": 42},
        "xgboost": {
            "n_estimators": 10, "max_depth": 3, "learning_rate": 0.1,
            "eval_metric": "aucpr", "random_state": 42,
        },
        "lightgbm": {
            "n_estimators": 10, "max_depth": 3, "learning_rate": 0.1, "random_state": 42
        },
    },
}


def make_imbalanced_data(n=500):
    X, y = make_classification(
        n_samples=n, n_features=10, weights=[0.85, 0.15],
        random_state=42
    )
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(10)]), pd.Series(y)


def test_smote_balances_classes():
    from src.features.engineer import apply_smote
    X, y = make_imbalanced_data()
    X_res, y_res = apply_smote(X, y, MOCK_CONFIG)
    counts = pd.Series(y_res).value_counts()
    assert counts[0] == counts[1], "SMOTE should balance classes"


def test_build_models_returns_five():
    from src.models.train import build_models
    models = build_models(MOCK_CONFIG)
    assert len(models) == 5


def test_evaluate_model_returns_metrics():
    from src.models.evaluate import evaluate_model
    X, y = make_imbalanced_data()
    model = LogisticRegression(max_iter=200, random_state=42).fit(X, y)
    metrics = evaluate_model("logistic_regression", model, X, y)
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert "ks_stat" in metrics
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_ks_statistic_range():
    from src.models.evaluate import compute_ks_statistic
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    ks = compute_ks_statistic(y_true, y_prob)
    assert 0.0 <= ks <= 1.0
