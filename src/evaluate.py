"""Threshold benchmarking and failure-mode analysis for NetSentry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from src.detector import AnomalyDetector
    from src.preprocess import DATA_DIR, TEST_FILENAME, load_and_preprocess
except ModuleNotFoundError:
    from detector import AnomalyDetector
    from preprocess import DATA_DIR, TEST_FILENAME, load_and_preprocess

DEFAULT_THRESHOLDS: Tuple[float, ...] = (0.01, 0.03, 0.05, 0.10, 0.15)
KEY_TRAFFIC_FEATURES: Tuple[str, ...] = ("dur", "sbytes", "dbytes", "spkts", "dpkts", "rate")


def _compute_binary_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> Dict[str, float | int]:
    """Compute Precision, Recall, F1, FPR, and confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "flagged": int(tp + fp),
        "flagged_pct": float(100.0 * (tp + fp) / len(y_pred)) if len(y_pred) else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _load_attack_categories(data_dir: Path | str, index: pd.Index) -> Optional[pd.Series]:
    """Load optional attack_cat column from test CSV aligned to X_test index."""
    test_path = Path(data_dir) / TEST_FILENAME
    if not test_path.exists():
        return None
    header = pd.read_csv(test_path, nrows=0)
    if "attack_cat" not in header.columns:
        return None
    cats = pd.read_csv(test_path, usecols=["attack_cat"])["attack_cat"].fillna("Unknown")
    return cats.reindex(index)


def analyze_failure_modes(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    attack_cats: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Quantify key false-negative and false-positive failure modes.

    Inspects benign-standardized feature deviations to distinguish stealth/low-and-slow
    missed attacks (false negatives) from heavy benign bursts (false positives).
    """
    y_true_arr = np.asarray(y_test, dtype=int)
    fn_mask = (y_true_arr == 1) & (y_pred == 0)
    tp_mask = (y_true_arr == 1) & (y_pred == 1)
    fp_mask = (y_true_arr == 0) & (y_pred == 1)
    tn_mask = (y_true_arr == 0) & (y_pred == 0)

    available_feats = [col for col in KEY_TRAFFIC_FEATURES if col in X_test.columns]

    # False negatives: stealth / low-and-slow attacks blending into benign traffic.
    fn_profile: Dict[str, Any] = {
        "count": int(fn_mask.sum()),
        "low_and_slow_count": 0,
        "low_and_slow_pct": 0.0,
        "median_z_vs_tp": {},
        "missed_attack_categories": [],
    }
    if fn_mask.any() and available_feats:
        X_fn = X_test.loc[fn_mask, available_feats]
        X_tp = X_test.loc[tp_mask, available_feats] if tp_mask.any() else pd.DataFrame()
        # Attacks whose key volume/rate/duration features stay within |z| <= 1.0 of benign mean.
        stealth_mask = (X_fn.abs() <= 1.0).all(axis=1)
        fn_profile["low_and_slow_count"] = int(stealth_mask.sum())
        fn_profile["low_and_slow_pct"] = float(100.0 * stealth_mask.mean())
        for feat in available_feats:
            fn_med = float(X_fn[feat].median())
            tp_med = float(X_tp[feat].median()) if not X_tp.empty else float("nan")
            fn_profile["median_z_vs_tp"][feat] = {
                "fn_median_z": fn_med,
                "tp_median_z": tp_med,
            }

    if attack_cats is not None and (y_true_arr == 1).any():
        attack_df = pd.DataFrame(
            {
                "attack_cat": attack_cats.loc[y_true_arr == 1].astype(str),
                "detected": y_pred[y_true_arr == 1],
            }
        )
        cat_stats = (
            attack_df.groupby("attack_cat", observed=False)["detected"]
            .agg(total="count", detected="sum")
            .reset_index()
        )
        cat_stats["missed"] = cat_stats["total"] - cat_stats["detected"]
        cat_stats["miss_rate_pct"] = 100.0 * cat_stats["missed"] / cat_stats["total"]
        cat_stats = cat_stats.sort_values(by=["miss_rate_pct", "missed"], ascending=False)
        fn_profile["missed_attack_categories"] = [
            {
                "category": str(row["attack_cat"]),
                "total": int(row["total"]),
                "missed": int(row["missed"]),
                "miss_rate_pct": float(row["miss_rate_pct"]),
            }
            for _, row in cat_stats.head(5).iterrows()
        ]

    # False positives: heavy benign traffic bursts triggering isolation splits.
    fp_profile: Dict[str, Any] = {
        "count": int(fp_mask.sum()),
        "benign_burst_count": 0,
        "benign_burst_pct": 0.0,
        "mean_z_vs_tn": {},
    }
    if fp_mask.any() and available_feats:
        X_fp = X_test.loc[fp_mask, available_feats]
        X_tn = X_test.loc[tn_mask, available_feats] if tn_mask.any() else pd.DataFrame()
        # Benign flows where any key traffic volume/rate/duration feature exceeds +2.0 std.
        burst_mask = (X_fp >= 2.0).any(axis=1)
        fp_profile["benign_burst_count"] = int(burst_mask.sum())
        fp_profile["benign_burst_pct"] = float(100.0 * burst_mask.mean())
        for feat in available_feats:
            fp_mean = float(X_fp[feat].mean())
            tn_mean = float(X_tn[feat].mean()) if not X_tn.empty else float("nan")
            fp_profile["mean_z_vs_tn"][feat] = {
                "fp_mean_z": fp_mean,
                "tn_mean_z": tn_mean,
            }

    return {
        "false_negatives": fn_profile,
        "false_positives": fp_profile,
    }


def evaluate_thresholds(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    reference_contamination: float = 0.03,
    n_estimators: int = 100,
    random_state: int = 42,
    data_dir: Path | str = DATA_DIR,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Benchmark Isolation Forest across contamination thresholds and analyze errors."""
    threshold_list = sorted(set(float(t) for t in thresholds))
    if not threshold_list:
        raise ValueError("thresholds must contain at least one value.")

    rows = []
    roc_auc: Optional[float] = None
    ref_preds: Optional[np.ndarray] = None
    closest_thresh = min(threshold_list, key=lambda t: abs(t - reference_contamination))

    for contamination in threshold_list:
        detector = AnomalyDetector(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        detector.fit(X_train, y_train)
        test_preds = detector.predict(X_test)

        if roc_auc is None:
            test_scores = detector.score(X_test)
            # Negate decision_function so higher values indicate higher anomaly likelihood.
            roc_auc = float(roc_auc_score(y_test, -test_scores))

        metrics = _compute_binary_metrics(y_test, test_preds)
        rows.append({"contamination": contamination, **metrics})

        if contamination == closest_thresh:
            ref_preds = test_preds

    results_df = pd.DataFrame(rows)
    attack_cats = _load_attack_categories(data_dir, X_test.index)
    assert ref_preds is not None
    failure_analysis = analyze_failure_modes(
        X_test=X_test,
        y_test=y_test,
        y_pred=ref_preds,
        attack_cats=attack_cats,
    )
    failure_analysis["reference_contamination"] = float(closest_thresh)
    failure_analysis["roc_auc"] = roc_auc

    return results_df, failure_analysis


def format_evaluation_summary(
    results_df: pd.DataFrame,
    failure_analysis: Dict[str, Any],
) -> str:
    """Format the threshold sweep table and failure-mode highlights for terminal output."""
    lines = ["=== NetSentry Threshold Benchmark ==="]
    roc_auc = failure_analysis.get("roc_auc")
    if roc_auc is not None:
        lines.append(f"Threshold-independent ROC-AUC (-decision_function): {roc_auc:.4f}")
    lines.append("")

    header = (
        f"{'Contam':>7} | {'Flagged':>14} | {'Precision':>9} | "
        f"{'Recall':>8} | {'F1-Score':>8} | {'FPR':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for _, row in results_df.iterrows():
        flagged_str = f"{int(row['flagged']):,} ({row['flagged_pct']:.1f}%)"
        lines.append(
            f"{row['contamination']:>7.2f} | {flagged_str:>14} | "
            f"{row['precision']:>9.4f} | {row['recall']:>8.4f} | "
            f"{row['f1']:>8.4f} | {row['fpr']:>8.4f}"
        )

    best_row = results_df.loc[results_df["f1"].idxmax()]
    lines.append("")
    lines.append(
        f"Best F1-Score: {best_row['f1']:.4f} at contamination={best_row['contamination']:.2f} "
        f"(Precision={best_row['precision']:.4f}, Recall={best_row['recall']:.4f}, FPR={best_row['fpr']:.4f})"
    )

    ref_c = failure_analysis.get("reference_contamination", 0.03)
    fn_info = failure_analysis["false_negatives"]
    fp_info = failure_analysis["false_positives"]

    lines.append("")
    lines.append(f"=== Failure Mode Analysis (at contamination={ref_c:.2f}) ===")
    lines.append(
        f"1. False Negatives (Missed Attacks): {fn_info['count']:,} flows\n"
        f"   - Low-and-slow / stealth profile (all key features within |z| <= 1.0): "
        f"{fn_info['low_and_slow_count']:,} ({fn_info['low_and_slow_pct']:.1f}% of missed attacks)"
    )
    if fn_info.get("missed_attack_categories"):
        top_missed = ", ".join(
            f"{item['category']} ({item['miss_rate_pct']:.1f}% missed)"
            for item in fn_info["missed_attack_categories"][:3]
        )
        lines.append(f"   - Highest-miss attack categories: {top_missed}")

    lines.append(
        f"2. False Positives (Benign Alerts): {fp_info['count']:,} flows\n"
        f"   - Benign burst / heavy-flow profile (any key feature >= +2.0 std): "
        f"{fp_info['benign_burst_count']:,} ({fp_info['benign_burst_pct']:.1f}% of false positives)"
    )
    mean_z = fp_info.get("mean_z_vs_tn", {})
    burst_highlights = [
        f"{feat} mean={vals['fp_mean_z']:+.2f}σ (vs TN {vals['tn_mean_z']:+.2f}σ)"
        for feat, vals in mean_z.items()
        if feat in ("dur", "sbytes", "dbytes", "rate")
    ]
    if burst_highlights:
        lines.append("   - Benign burst signatures: " + "; ".join(burst_highlights))

    return "\n".join(lines)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, _ = load_and_preprocess()
    df_results, failures = evaluate_thresholds(X_train, X_test, y_train, y_test)
    print(format_evaluation_summary(df_results, failures))
