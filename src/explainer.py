"""SHAP-based explainability engine for NetSentry Isolation Forest alerts."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap

try:
    from src.detector import AnomalyDetector
    from src.preprocess import load_and_preprocess
except ModuleNotFoundError:
    from detector import AnomalyDetector
    from preprocess import load_and_preprocess

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "dur": "flow duration",
    "spkts": "source-to-destination packet count",
    "dpkts": "destination-to-source packet count",
    "sbytes": "source-to-destination byte volume",
    "dbytes": "destination-to-source byte volume",
    "rate": "packet transmission rate",
    "sttl": "source-to-destination TTL",
    "dttl": "destination-to-source TTL",
    "sload": "source bits per second",
    "dload": "destination bits per second",
    "sloss": "source packets retransmitted or dropped",
    "dloss": "destination packets retransmitted or dropped",
    "sinpkt": "source inter-packet arrival time",
    "dinpkt": "destination inter-packet arrival time",
    "sjit": "source jitter",
    "djit": "destination jitter",
    "swin": "source TCP window size",
    "stcpb": "source TCP base sequence number",
    "dtcpb": "destination TCP base sequence number",
    "dwin": "destination TCP window size",
    "tcprtt": "TCP connection setup round-trip time",
    "synack": "SYN-to-SYN_ACK latency",
    "ackdat": "SYN_ACK-to-ACK latency",
    "smean": "mean packet size from source",
    "dmean": "mean packet size from destination",
    "trans_depth": "HTTP pipelined connection depth",
    "response_body_len": "HTTP response body size",
    "ct_srv_src": "connections to same service from source",
    "ct_state_ttl": "connections sharing state and TTL",
    "ct_dst_ltm": "recent connections to destination",
    "ct_src_dport_ltm": "recent connections from source to destination port",
    "ct_dst_sport_ltm": "recent connections from destination to source port",
    "ct_dst_src_ltm": "recent connections between source and destination",
    "is_ftp_login": "FTP login session flag",
    "ct_ftp_cmd": "FTP command count in flow",
    "ct_flw_http_mthd": "HTTP method count in flow",
    "ct_src_ltm": "recent connections from source",
    "ct_srv_dst": "connections to same service at destination",
    "is_sm_ips_ports": "identical source/destination IP and port flag",
}


def _describe_direction(z_score: float) -> str:
    """Map a baseline-relative z-score to a plain-English qualifier."""
    if z_score >= 0.5:
        return "elevated"
    if z_score <= -0.5:
        return "abnormally low"
    return "atypical"


def _join_clauses(clauses: List[str]) -> str:
    """Join English phrases naturally with commas and 'and'."""
    if not clauses:
        return ""
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]} and {clauses[1]}"
    return ", ".join(clauses[:-1]) + f", and {clauses[-1]}"


class FlowExplainer:
    """Computes TreeSHAP explanations for flagged Isolation Forest flows."""

    def __init__(
        self,
        model: Any,
        X_benign_train: pd.DataFrame,
        background_size: int = 100,
        random_state: int = 42,
    ) -> None:
        if X_benign_train.empty:
            raise ValueError("X_benign_train must contain at least one row.")

        sample_n = min(background_size, len(X_benign_train))
        bg = shap.sample(X_benign_train, sample_n, random_state=random_state)

        self.explainer = shap.TreeExplainer(model, data=bg)
        self.feature_names = list(X_benign_train.columns)
        self.means = X_benign_train.mean(axis=0)
        self.stds = X_benign_train.std(axis=0).fillna(1e-9).replace(0.0, 1e-9)

    def explain_flows(
        self,
        X_flagged: pd.DataFrame,
        scores: np.ndarray,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Explain flagged flows using their strongest negative SHAP contributors."""
        if X_flagged.empty:
            return []

        scores_arr = np.asarray(scores, dtype=float)
        if len(scores_arr) != len(X_flagged):
            raise ValueError("Length of scores must match number of rows in X_flagged.")

        raw_shap = self.explainer.shap_values(X_flagged)
        shap_values = np.asarray(raw_shap, dtype=float)
        if shap_values.ndim == 1:
            shap_values = shap_values.reshape(1, -1)

        k = min(top_k, len(self.feature_names))
        explanations: List[Dict[str, Any]] = []

        for row_pos in range(len(X_flagged)):
            raw_idx = X_flagged.index[row_pos]
            flow_index = int(raw_idx) if isinstance(raw_idx, (np.integer, int)) else raw_idx
            anomaly_score = float(scores_arr[row_pos])
            row_shap = shap_values[row_pos]

            # More negative IsolationForest decision_function = more anomalous,
            # so most negative SHAP values drive the anomaly flag.
            top_indices = np.argsort(row_shap)[:k]

            top_features: List[Dict[str, Any]] = []
            clauses: List[str] = []

            for feat_idx in top_indices:
                feat_name = self.feature_names[int(feat_idx)]
                desc = FEATURE_DESCRIPTIONS.get(feat_name, feat_name)
                val = float(X_flagged.iloc[row_pos, int(feat_idx)])
                z_score = (val - float(self.means[feat_name])) / float(self.stds[feat_name])
                shap_val = float(row_shap[int(feat_idx)])

                direction = _describe_direction(z_score)
                clauses.append(
                    f"{direction} {desc} (`{feat_name}`, {z_score:+.1f}σ, SHAP {shap_val:.3f})"
                )
                top_features.append(
                    {
                        "feature": feat_name,
                        "description": desc,
                        "z_score": float(z_score),
                        "shap_value": shap_val,
                    }
                )

            summary = f"Flagged primarily due to {_join_clauses(clauses)}."
            explanations.append(
                {
                    "flow_index": flow_index,
                    "anomaly_score": anomaly_score,
                    "summary": summary,
                    "top_features": top_features,
                }
            )

        return explanations


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, _ = load_and_preprocess()

    detector = AnomalyDetector(
        n_estimators=100,
        contamination=0.03,
        random_state=42,
        n_jobs=-1,
    )
    detector.fit(X_train, y_train)

    X_benign_train = X_train.loc[y_train == 0]
    explainer = FlowExplainer(detector.model, X_benign_train)

    test_scores = detector.score(X_test)
    top5_pos = np.argsort(test_scores)[:5]
    X_top5 = X_test.iloc[top5_pos]
    scores_top5 = test_scores[top5_pos]
    labels_top5 = y_test.iloc[top5_pos]

    explanations = explainer.explain_flows(X_top5, scores_top5, top_k=3)

    print("=== NetSentry Day 2 SHAP Explanations (Top 5 Most Anomalous Flows) ===")
    for rank, (item, true_label) in enumerate(zip(explanations, labels_top5), start=1):
        label_str = "ATTACK (1)" if int(true_label) == 1 else "NORMAL (0)"
        print(
            f"\n#{rank} | flow_index={item['flow_index']} | "
            f"score={item['anomaly_score']:.6f} | true_label={label_str}"
        )
        print(f"  Summary: {item['summary']}")
        for feat in item["top_features"]:
            print(
                f"    - {feat['feature']} ({feat['description']}): "
                f"z={feat['z_score']:+.2f}σ, SHAP={feat['shap_value']:+.4f}"
            )
