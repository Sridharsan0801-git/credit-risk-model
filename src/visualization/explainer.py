"""
Model explainability using SHAP and LIME.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular
from pathlib import Path

from src.utils.helpers import load_config, get_logger, ensure_dirs

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# SHAP
# ─────────────────────────────────────────────

def get_shap_explainer(model, X_train: pd.DataFrame, model_name: str):
    """Return the appropriate SHAP explainer for the model type."""
    tree_models = {"random_forest", "decision_tree", "xgboost", "lightgbm"}
    if model_name in tree_models:
        return shap.TreeExplainer(model)
    else:
        background = shap.sample(X_train, 100)
        return shap.LinearExplainer(model, background)


def shap_summary_plot(
    model,
    X_test: pd.DataFrame,
    model_name: str,
    config: dict = None,
):
    """Global feature importance — SHAP beeswarm summary plot."""
    if config is None:
        config = load_config()
    out_dir = config["paths"]["reports"]
    ensure_dirs(out_dir)

    logger.info(f"Computing SHAP values for {model_name} ...")
    explainer = get_shap_explainer(model, X_test, model_name)

    sample = X_test.sample(
        n=min(500, len(X_test)),
        random_state=config["data"]["random_state"],
    )
    shap_values = explainer.shap_values(sample)

    # For binary classification some explainers return a list [neg, pos]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        sample,
        max_display=config["shap"]["max_display"],
        show=False,
    )
    plt.title(f"SHAP Summary — {model_name}", pad=12)
    plt.tight_layout()
    path = Path(out_dir) / f"shap_summary_{model_name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP summary saved → {path}")


def shap_bar_plot(
    model,
    X_test: pd.DataFrame,
    model_name: str,
    config: dict = None,
):
    """Global mean |SHAP| bar chart — cleaner for executive reports."""
    if config is None:
        config = load_config()
    out_dir = config["paths"]["reports"]
    ensure_dirs(out_dir)

    explainer = get_shap_explainer(model, X_test, model_name)
    sample = X_test.sample(n=min(300, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": X_test.columns, "importance": mean_abs})
        .sort_values("importance", ascending=True)
        .tail(20)
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(importance_df["feature"], importance_df["importance"], color="#4C72B0")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Top 20 Features by SHAP Importance — {model_name}")
    plt.tight_layout()
    path = Path(out_dir) / f"shap_bar_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close()
    logger.info(f"SHAP bar chart saved → {path}")


def shap_waterfall_plot(
    model,
    X_test: pd.DataFrame,
    model_name: str,
    instance_idx: int = 0,
    config: dict = None,
):
    """Local explanation — waterfall plot for a single prediction."""
    if config is None:
        config = load_config()
    out_dir = config["paths"]["reports"]
    ensure_dirs(out_dir)

    explainer = get_shap_explainer(model, X_test, model_name)
    instance = X_test.iloc[[instance_idx]]
    shap_values = explainer(instance)

    # explainer() returns Explanation object; handle list case
    if hasattr(shap_values, "values") and shap_values.values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[0], show=False)
    plt.title(f"SHAP Waterfall — {model_name} (instance {instance_idx})", pad=12)
    plt.tight_layout()
    path = Path(out_dir) / f"shap_waterfall_{model_name}_idx{instance_idx}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP waterfall saved → {path}")


# ─────────────────────────────────────────────
# LIME
# ─────────────────────────────────────────────

def lime_explain_instance(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_name: str,
    instance_idx: int = 0,
    num_features: int = 15,
    config: dict = None,
):
    """LIME local explanation for a single instance."""
    if config is None:
        config = load_config()
    out_dir = config["paths"]["reports"]
    ensure_dirs(out_dir)

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=["Good Loan", "Default"],
        mode="classification",
        random_state=config["data"]["random_state"],
    )

    instance = X_test.iloc[instance_idx].values
    exp = explainer.explain_instance(
        instance,
        model.predict_proba,
        num_features=num_features,
    )

    fig = exp.as_pyplot_figure()
    fig.suptitle(f"LIME Explanation — {model_name} (instance {instance_idx})", y=1.01)
    plt.tight_layout()
    path = Path(out_dir) / f"lime_{model_name}_idx{instance_idx}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"LIME explanation saved → {path}")

    # Also return the explanation object for notebook use
    return exp


def run_all_explanations(
    fitted_models: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    config: dict = None,
):
    """Run SHAP summary + bar + waterfall and LIME for all models."""
    if config is None:
        config = load_config()

    # Best model (skip LR for SHAP tree explainer; it uses LinearExplainer automatically)
    for name, model in fitted_models.items():
        logger.info(f"\n── Explaining {name} ──")
        try:
            shap_summary_plot(model, X_test, name, config)
            shap_bar_plot(model, X_test, name, config)
            shap_waterfall_plot(model, X_test, name, instance_idx=0, config=config)
            lime_explain_instance(model, X_train, X_test, name, instance_idx=0, config=config)
        except Exception as e:
            logger.warning(f"Explainability failed for {name}: {e}")


if __name__ == "__main__":
    from src.data.preprocessor import preprocess
    from src.features.engineer import engineer_features, apply_smote, scale_features
    from src.models.train import train_all

    cfg = load_config()
    X_train, X_test, y_train, y_test, _ = preprocess(cfg)
    X_train = engineer_features(X_train)
    X_test = engineer_features(X_test)
    X_res, y_res = apply_smote(X_train, y_train, cfg)
    X_res_sc, X_test_sc, _ = scale_features(X_res, X_test)

    fitted = train_all(X_res, y_res, X_res_sc, cfg)
    run_all_explanations(fitted, X_res, X_test, cfg)
