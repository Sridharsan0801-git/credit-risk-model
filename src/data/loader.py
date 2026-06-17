"""
Data loading and initial validation for LendingClub dataset.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from src.utils.helpers import load_config, get_logger

logger = get_logger(__name__)


def load_raw_data(config: dict = None) -> pd.DataFrame:
    """
    Load LendingClub CSV and return a DataFrame.
    Applies optional sampling for faster iteration during development.
    """
    if config is None:
        config = load_config()

    path = config["paths"]["raw_data"]
    sample_size = config["data"].get("sample_size")

    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download it from: https://www.kaggle.com/datasets/wordsforthewise/lending-club\n"
            "and place the CSV in data/raw/"
        )

    logger.info(f"Loading data from {path} ...")

    # LendingClub CSVs often have trailing rows with notes — skip them
    df = pd.read_csv(
        path,
        low_memory=False,
        skipfooter=2,
        engine="python",
    )

    logger.info(f"Raw shape: {df.shape}")

    if sample_size:
        df = df.sample(n=min(sample_size, len(df)), random_state=config["data"]["random_state"])
        logger.info(f"Sampled {len(df):,} rows for development run.")

    return df


def validate_data(df: pd.DataFrame, config: dict = None) -> None:
    """Basic sanity checks on the loaded DataFrame."""
    if config is None:
        config = load_config()

    target = config["data"]["target_column"]

    assert target in df.columns, f"Target column '{target}' not found!"
    assert len(df) > 0, "DataFrame is empty!"

    null_pct = df.isnull().mean().sort_values(ascending=False)
    high_null = null_pct[null_pct > 0.5]
    if len(high_null):
        logger.warning(
            f"{len(high_null)} columns have >50% nulls. "
            "They will be dropped during preprocessing."
        )

    logger.info("✅ Data validation passed.")
    logger.info(f"  Rows: {len(df):,}  |  Columns: {df.shape[1]}")
    logger.info(f"  Target distribution:\n{df[target].value_counts(normalize=True).round(3)}")


if __name__ == "__main__":
    cfg = load_config()
    df = load_raw_data(cfg)
    validate_data(df, cfg)
