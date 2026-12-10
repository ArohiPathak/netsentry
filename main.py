"""Unified CLI entry point for NetSentry anomaly detection and SHAP forensics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.detector import AnomalyDetector
from src.evaluate import (
    DEFAULT_THRESHOLDS,
    evaluate_thresholds,
    format_evaluation_summary,
)
from src.explainer import FlowExplainer
from src.preprocess import DATA_DIR, load_and_preprocess
from src.report import (
    build_forensic_report,
    export_report,
    format_terminal_report,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the NetSentry pipeline."""
    parser = argparse.ArgumentParser(
        prog="netsentry",
        description="NetSentry: Explainable network anomaly detection using Isolation Forest and SHAP.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR,
        help="Path to dataset directory containing UNSW-NB15 CSVs (default: data/).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.03,
        help="Isolation Forest contamination threshold in (0, 0.5] (default: 0.03).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of most anomalous flagged flows to explain with SHAP (default: 5).",
    )
    parser.add_argument(
        "--top-features",
        type=int,
        default=3,
        help="Number of top negative SHAP features shown per flagged flow (default: 3).",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run multi-threshold benchmarking and failure-mode analysis.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="Contamination thresholds to sweep when --evaluate is enabled.",
    )
    parser.add_argument(
        "--export",
        type=Path,
        default=None,
        help="Optional file path (.json or .md) to export the forensic report.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown", "md"),
        default=None,
        help="Explicit export format override if not inferred from --export extension.",
    )

    args = parser.parse_args(argv)
    if not (0.0 < args.contamination <= 0.5):
        parser.error("--contamination must be in the range (0.0, 0.5].")
    if args.top_k < 0:
        parser.error("--top-k must be >= 0.")
    if args.top_features < 1:
        parser.error("--top-features must be >= 1.")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    """Run the NetSentry detection, explanation, evaluation, and reporting CLI."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    X_train, X_test, y_train, y_test, _ = load_and_preprocess(args.data)

    eval_df = None
    failure_analysis = None
    if args.evaluate:
        eval_df, failure_analysis = evaluate_thresholds(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            thresholds=args.thresholds,
            reference_contamination=args.contamination,
            data_dir=args.data,
        )
        print(format_evaluation_summary(eval_df, failure_analysis))
        print()

    detector = AnomalyDetector(
        n_estimators=100,
        contamination=args.contamination,
        random_state=42,
        n_jobs=-1,
    )
    detector.fit(X_train, y_train)

    test_scores = detector.score(X_test)
    test_preds = detector.predict(X_test)
    flagged_positions = np.flatnonzero(test_preds == 1)

    explanations = []
    if args.top_k > 0 and len(flagged_positions) > 0:
        sorted_flagged = flagged_positions[np.argsort(test_scores[flagged_positions])]
        selected_positions = sorted_flagged[: args.top_k]
        explainer = FlowExplainer(detector.model, X_train.loc[y_train == 0])
        explanations = explainer.explain_flows(
            X_flagged=X_test.iloc[selected_positions],
            scores=test_scores[selected_positions],
            top_k=args.top_features,
        )

    metadata = {
        "data_dir": str(args.data),
        "contamination": float(args.contamination),
        "n_features": int(X_train.shape[1]),
        "n_train_benign": int((y_train == 0).sum()),
        "n_test_flows": int(len(X_test)),
        "n_flagged_total": int(len(flagged_positions)),
        "top_k_flows": int(args.top_k),
        "top_features_per_flow": int(args.top_features),
    }
    report = build_forensic_report(explanations, y_test=y_test, metadata=metadata)
    print(format_terminal_report(report))

    if args.export is not None:
        saved_path = export_report(
            report=report,
            output_path=args.export,
            fmt=args.format,
            evaluation_df=eval_df,
            failure_analysis=failure_analysis,
        )
        print(f"\nExported report to: {saved_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
