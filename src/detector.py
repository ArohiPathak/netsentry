"""Baseline Isolation Forest anomaly detector for NetSentry."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

try:
    from src.preprocess import load_and_preprocess
except ModuleNotFoundError:
    from preprocess import load_and_preprocess


class AnomalyDetector:
    """Wrapper around scikit-learn IsolationForest trained on benign traffic."""

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.03,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Optional[pd.Series] = None,
    ) -> "AnomalyDetector":
        """Fit Isolation Forest strictly on normal (``y_train == 0``) flows."""
        if y_train is not None:
            normal_mask = y_train == 0
            if not normal_mask.any():
                raise ValueError("No normal samples (y_train == 0) available for fitting.")
            X_benign = X_train.loc[normal_mask]
        else:
            X_benign = X_train

        self.model.fit(X_benign)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Return Isolation Forest decision_function scores (more negative = more anomalous)."""
        return self.model.decision_function(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return binary anomaly predictions (1 = anomaly, 0 = normal)."""
        raw_preds = self.model.predict(X)
        return (raw_preds == -1).astype(int)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, _ = load_and_preprocess()

    detector = AnomalyDetector(
        n_estimators=100,
        contamination=0.03,
        random_state=42,
        n_jobs=-1,
    )
    detector.fit(X_train, y_train)

    test_scores = detector.score(X_test)
    test_preds = detector.predict(X_test)

    n_features = X_train.shape[1]
    n_benign_train = int((y_train == 0).sum())
    n_flagged = int(test_preds.sum())
    pct_flagged = 100.0 * n_flagged / len(test_preds)

    print("=== NetSentry Day 1 Baseline Pipeline ===")
    print(f"Number of features:      {n_features}")
    print(f"X_train shape:           {X_train.shape} (benign baseline rows: {n_benign_train:,})")
    print(f"X_test shape:            {X_test.shape}")
    print(f"Anomaly score min:       {np.min(test_scores):.6f}")
    print(f"Anomaly score median:    {np.median(test_scores):.6f}")
    print(f"Anomaly score max:       {np.max(test_scores):.6f}")
    print(f"Total flagged anomalies: {n_flagged:,} / {len(test_preds):,} ({pct_flagged:.2f}%)")
