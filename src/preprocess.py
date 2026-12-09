"""Data loading and preprocessing pipeline for NetSentry.

Prevents label leakage by separating ground-truth labels, dropping identifiers
and categorical metadata, imputing invalid values using training medians, and
fitting a ``StandardScaler`` strictly on normal (``label == 0``) training flows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

TRAIN_FILENAME = "UNSW_NB15_training-set.csv"
TEST_FILENAME = "UNSW_NB15_testing-set.csv"

LEAKAGE_AND_CATEGORICAL_COLS = ("id", "label", "attack_cat", "proto", "service", "state")


def _extract_features_and_labels(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate binary ground-truth labels and keep numerical flow features only."""
    if "label" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'label' column.")

    y = df["label"].astype(int).copy()
    cols_to_drop = [col for col in LEAKAGE_AND_CATEGORICAL_COLS if col in df.columns]
    X = df.drop(columns=cols_to_drop)

    # Keep only numerical network flow features.
    X = X.select_dtypes(include=[np.number]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y


def load_and_preprocess(
    data_dir: Path | str = DATA_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """Load UNSW-NB15 CSVs and return benign-scaled train/test DataFrames and labels.

    Returns
    -------
    X_train_scaled : pd.DataFrame
        Scaled training feature matrix preserving feature names and row indices.
    X_test_scaled : pd.DataFrame
        Scaled testing feature matrix preserving feature names and row indices.
    y_train : pd.Series
        Binary training labels (0 = normal, 1 = attack).
    y_test : pd.Series
        Binary testing labels (0 = normal, 1 = attack).
    scaler : StandardScaler
        Scaler fitted strictly on normal (``y_train == 0``) training traffic.
    """
    data_path = Path(data_dir)
    train_path = data_path / TRAIN_FILENAME
    test_path = data_path / TEST_FILENAME

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Dataset CSVs not found in {data_path}. Run 'python src/fetch_data.py' first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train, y_train = _extract_features_and_labels(train_df)
    X_test, y_test = _extract_features_and_labels(test_df)

    # Align test feature columns to training feature order.
    X_test = X_test.reindex(columns=X_train.columns)

    # Median-impute NaNs using training medians only (no test leakage).
    train_medians = X_train.median(numeric_only=True).fillna(0.0)
    X_train = X_train.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    # Fit StandardScaler strictly on normal (y_train == 0) training traffic.
    normal_mask = y_train == 0
    if not normal_mask.any():
        raise ValueError("No normal samples (label == 0) found in training data.")

    scaler = StandardScaler()
    scaler.fit(X_train.loc[normal_mask])

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, _ = load_and_preprocess()
    print(f"Features:     {X_train.shape[1]}")
    print(f"X_train:      {X_train.shape} (normal={(y_train == 0).sum():,}, attack={(y_train == 1).sum():,})")
    print(f"X_test:       {X_test.shape} (normal={(y_test == 0).sum():,}, attack={(y_test == 1).sum():,})")
    print(f"Any NaNs:     train={X_train.isna().any().any()}, test={X_test.isna().any().any()}")
