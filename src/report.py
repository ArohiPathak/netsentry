"""Forensic summary formatting and JSON/Markdown report export for NetSentry."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

def _sanitize_value(value: Any, key_hint: str = "") -> Any:
    cwd = Path.cwd().resolve()
    if isinstance(value, dict):
        return {k: _sanitize_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(item, key_hint) for item in value]
    if isinstance(value, (str, Path)):
        text = str(value)
        if "\\" in text or "/" in text or any(word in key_hint.lower() for word in ("path", "dir", "file", "data")):
            try:
                return Path(text).resolve().relative_to(cwd).as_posix()
            except ValueError:
                return Path(text).name
    return value

    if not metadata:
        return {}
    clean: Dict[str, Any] = {}
    cwd = Path.cwd().resolve()
    for key, value in metadata.items():
        if isinstance(value, (str, Path)) and ("\\" in str(value) or "/" in str(value) or "path" in key.lower() or "data" in key.lower()):
            try:
                clean[key] = Path(value).resolve().relative_to(cwd).as_posix()
            except ValueError:
                clean[key] = Path(value).name
        else:
            clean[key] = value
    return clean
    
def build_forensic_report(
    explanations: List[Dict[str, Any]],
    y_test: Optional[pd.Series] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble a structured forensic report from FlowExplainer outputs."""
    flows: List[Dict[str, Any]] = []
    for rank, item in enumerate(explanations, start=1):
        flow_idx = item["flow_index"]
        entry: Dict[str, Any] = {
            "rank": rank,
            "flow_index": flow_idx,
            "anomaly_score": float(item["anomaly_score"]),
            "summary": str(item["summary"]),
            "top_features": [
                {
                    "feature": str(feat["feature"]),
                    "description": str(feat["description"]),
                    "z_score": float(feat["z_score"]),
                    "shap_value": float(feat["shap_value"]),
                }
                for feat in item.get("top_features", [])
            ],
        }
        if y_test is not None and flow_idx in y_test.index:
            label_int = int(y_test.loc[flow_idx])
            entry["true_label"] = label_int
            entry["true_label_name"] = "ATTACK" if label_int == 1 else "NORMAL"
        flows.append(entry)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": _sanitize_value(metadata or {}),
        "flagged_flows": flows,
    }



def format_terminal_report(report: Dict[str, Any]) -> str:
    """Format the forensic report into a readable terminal summary."""
    meta = report.get("metadata", {})
    flows = report.get("flagged_flows", [])

    lines = ["=== NetSentry Forensic Anomaly Summary ==="]
    if meta:
        meta_parts = []
        if "contamination" in meta:
            meta_parts.append(f"contamination={meta['contamination']:.2f}")
        if "n_test_flows" in meta:
            meta_parts.append(f"test_flows={meta['n_test_flows']:,}")
        if "n_flagged_total" in meta:
            meta_parts.append(f"flagged={meta['n_flagged_total']:,}")
        if meta_parts:
            lines.append("Run config: " + " | ".join(meta_parts))
    lines.append(f"Explained top {len(flows)} most anomalous flagged flow(s):")

    if not flows:
        lines.append("\nNo flagged flows to explain.")
        return "\n".join(lines)

    for flow in flows:
        label_suffix = (
            f" | true_label={flow['true_label_name']} ({flow['true_label']})"
            if "true_label" in flow
            else ""
        )
        lines.append("")
        lines.append(
            f"[#{flow['rank']}] Flow Index: {flow['flow_index']} | "
            f"Anomaly Score: {flow['anomaly_score']:.6f}{label_suffix}"
        )
        lines.append(f"  Summary: {flow['summary']}")
        lines.append(
            f"  {'Feature':<18} {'Description':<42} {'Z-Score':>10} {'SHAP':>10}"
        )
        lines.append("  " + "-" * 83)
        for feat in flow["top_features"]:
            desc = feat["description"]
            if len(desc) > 40:
                desc = desc[:37] + "..."
            lines.append(
                f"  {feat['feature']:<18} {desc:<42} "
                f"{feat['z_score']:>+9.2f}σ {feat['shap_value']:>+10.4f}"
            )

    return "\n".join(lines)


def format_markdown_report(
    report: Dict[str, Any],
    evaluation_df: Optional[pd.DataFrame] = None,
    failure_analysis: Optional[Dict[str, Any]] = None,
) -> str:
    """Render the forensic summary (and optional evaluation results) as Markdown."""
    meta = report.get("metadata", {})
    flows = report.get("flagged_flows", [])

    lines = [
        "# NetSentry Forensic Anomaly Report",
        "",
        f"- **Generated at (UTC):** `{report.get('generated_at', 'N/A')}`",
    ]
    for key, val in meta.items():
        lines.append(f"- **{key}:** `{val}`")

    if evaluation_df is not None and not evaluation_df.empty:
        lines.extend(["", "## Threshold Benchmark", ""])
        if failure_analysis and failure_analysis.get("roc_auc") is not None:
            lines.append(
                f"- **ROC-AUC (`-decision_function`):** `{failure_analysis['roc_auc']:.4f}`"
            )
            lines.append("")
        lines.append("| Contamination | Flagged | Precision | Recall | F1-Score | FPR |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, row in evaluation_df.iterrows():
            lines.append(
                f"| {row['contamination']:.2f} | "
                f"{int(row['flagged']):,} ({row['flagged_pct']:.1f}%) | "
                f"{row['precision']:.4f} | {row['recall']:.4f} | "
                f"{row['f1']:.4f} | {row['fpr']:.4f} |"
            )

    if failure_analysis:
        ref_c = failure_analysis.get("reference_contamination", 0.03)
        fn_info = failure_analysis.get("false_negatives", {})
        fp_info = failure_analysis.get("false_positives", {})
        lines.extend(
            [
                "",
                f"## Failure Mode Analysis (contamination={ref_c:.2f})",
                "",
                f"- **False Negatives (Missed Attacks):** `{fn_info.get('count', 0):,}` "
                f"({fn_info.get('low_and_slow_count', 0):,} / "
                f"{fn_info.get('low_and_slow_pct', 0.0):.1f}% low-and-slow within `|z| <= 1.0`)",
                f"- **False Positives (Benign Alerts):** `{fp_info.get('count', 0):,}` "
                f"({fp_info.get('benign_burst_count', 0):,} / "
                f"{fp_info.get('benign_burst_pct', 0.0):.1f}% benign bursts `>= +2.0σ`)",
            ]
        )

    lines.extend(["", f"## Top {len(flows)} Flagged Flows", ""])
    if not flows:
        lines.append("No flagged flows to explain.")
        return "\n".join(lines) + "\n"

    for flow in flows:
        label_text = (
            f" | **True Label:** `{flow['true_label_name']}` ({flow['true_label']})"
            if "true_label" in flow
            else ""
        )
        lines.extend(
            [
                f"### #{flow['rank']} — Flow `{flow['flow_index']}`",
                "",
                f"- **Anomaly Score:** `{flow['anomaly_score']:.6f}`{label_text}",
                f"- **Forensic Summary:** {flow['summary']}",
                "",
                "| Feature | Description | Z-Score | SHAP Value |",
                "| :--- | :--- | ---: | ---: |",
            ]
        )
        for feat in flow["top_features"]:
            lines.append(
                f"| `{feat['feature']}` | {feat['description']} | "
                f"{feat['z_score']:+.2f}σ | {feat['shap_value']:+.4f} |"
            )
        lines.append("")

    return "\n".join(lines)


def _infer_format(output_path: Path, fmt: Optional[str]) -> str:
    """Resolve export format ('json' or 'markdown') from explicit flag or extension."""
    if fmt is not None:
        normalized = fmt.strip().lower()
        if normalized in ("json", "md", "markdown"):
            return "markdown" if normalized == "md" else normalized
        raise ValueError(f"Unsupported export format '{fmt}'. Choose 'json' or 'markdown'.")

    suffix = output_path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in (".md", ".markdown"):
        return "markdown"
    raise ValueError(
        f"Cannot infer export format from extension '{suffix}'. "
        "Use a .json or .md filename."
    )


def export_report(
    report: Dict[str, Any],
    output_path: Path | str,
    fmt: Optional[str] = None,
    evaluation_df: Optional[pd.DataFrame] = None,
    failure_analysis: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export the forensic report (and optional evaluation summary) to JSON or Markdown."""
    dest = Path(output_path)
    resolved_fmt = _infer_format(dest, fmt)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if resolved_fmt == "json":
        payload: Dict[str, Any] = dict(report)
        if evaluation_df is not None:
            payload["evaluation"] = evaluation_df.to_dict(orient="records")
        if failure_analysis is not None:
            payload["failure_analysis"] = failure_analysis
        dest.write_text(json.dumps(_sanitize_value(payload), indent=2), encoding="utf-8")

    else:
        markdown = format_markdown_report(
            report,
            evaluation_df=evaluation_df,
            failure_analysis=failure_analysis,
        )
        dest.write_text(markdown, encoding="utf-8")

    return dest
