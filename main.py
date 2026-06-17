"""
main.py — End-to-end Credit Risk Modeling Pipeline
Run: python main.py
"""

import time
import pandas as pd
from pathlib import Path

from src.utils.helpers import load_config, get_logger, ensure_dirs
from src.data.loader import load_raw_data, validate_data
from src.data.preprocessor import (
    create_binary_target,
    drop_low_quality_columns,
    impute_missing,
    encode_categoricals,
    split_data,
)
from src.features.engineer import engineer_features, apply_smote, scale_features
from src.models.train import train_all, save_models
from src.models.evaluate import (
    evaluate_all,
    plot_roc_curves,
    plot_pr_curves,
    plot_confusion_matrix,
)
from src.visualization.explainer import run_all_explanations

logger = get_logger("main")


def run_pipeline():
    start = time.time()
    cfg = load_config()

    ensure_dirs(
        cfg["paths"]["processed_data"],
        cfg["paths"].get("models", "models/"),
        cfg["paths"]["reports"],
    )

    # ── 1. Load & Validate ──────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 1 — Load & Validate")
    logger.info("=" * 55)
    df = load_raw_data(cfg)
    validate_data(df, cfg)

    # ── 2. Preprocess ───────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 2 — Preprocess")
    logger.info("=" * 55)
    df = create_binary_target(df, cfg)
    df = drop_low_quality_columns(df, cfg)
    df = impute_missing(df, cfg)
    df, encoders = encode_categoricals(df, cfg)
    X_train, X_test, y_train, y_test = split_data(df, cfg)

    # Save processed test set for later analysis
    proc_path = Path(cfg["paths"]["processed_data"]) / "test_set.parquet"
    X_test.assign(target=y_test.values).to_parquet(proc_path, index=False)
    logger.info(f"Processed test set saved → {proc_path}")

    # ── 3. Feature Engineering + SMOTE ─────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 3 — Feature Engineering + SMOTE")
    logger.info("=" * 55)
    X_train = engineer_features(X_train)
    X_test = engineer_features(X_test)
    X_res, y_res = apply_smote(X_train, y_train, cfg)
    X_res_scaled, X_test_scaled, scaler = scale_features(X_res, X_test)

    # ── 4. Train Models ─────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 4 — Train Models")
    logger.info("=" * 55)
    fitted_models = train_all(X_res, y_res, X_res_scaled, cfg)
    save_models(fitted_models, cfg)

    # ── 5. Evaluate ─────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 5 — Evaluate")
    logger.info("=" * 55)
    metrics_df = evaluate_all(fitted_models, X_test, y_test, X_test_scaled, cfg)

    # Save metrics CSV
    metrics_path = Path(cfg["paths"]["reports"]) / "model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    logger.info(f"Metrics saved → {metrics_path}")

    # ROC + PR curves
    plot_roc_curves(fitted_models, X_test, y_test, X_test_scaled, cfg)
    plot_pr_curves(fitted_models, X_test, y_test, X_test_scaled, cfg)

    # Confusion matrix for best model
    best_model_name = metrics_df.iloc[0]["model"]
    plot_confusion_matrix(
        best_model_name,
        fitted_models[best_model_name],
        X_test,
        y_test,
        X_test_scaled,
        cfg,
    )

    # ── 6. Explainability ────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("STEP 6 — Explainability (SHAP + LIME)")
    logger.info("=" * 55)
    run_all_explanations(fitted_models, X_res, X_test, cfg)

    elapsed = round(time.time() - start, 1)
    logger.info("=" * 55)
    logger.info(f"✅ Pipeline complete in {elapsed}s")
    logger.info(f"   Best model : {best_model_name}")
    logger.info(f"   PR-AUC     : {metrics_df.iloc[0]['pr_auc']}")
    logger.info(f"   ROC-AUC    : {metrics_df.iloc[0]['roc_auc']}")
    logger.info(f"   KS stat    : {metrics_df.iloc[0]['ks_stat']}")
    logger.info("=" * 55)

    return fitted_models, metrics_df


if __name__ == "__main__":
    run_pipeline()
