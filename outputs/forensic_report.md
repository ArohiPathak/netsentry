# NetSentry Forensic Anomaly Report

- **Generated at (UTC):** `2026-12-10T06:21:28+00:00`
- **data_dir:** `data`
- **contamination:** `0.03`
- **n_features:** `39`
- **n_train_benign:** `56000`
- **n_test_flows:** `82332`
- **n_flagged_total:** `9526`
- **top_k_flows:** `5`
- **top_features_per_flow:** `3`

## Threshold Benchmark

- **ROC-AUC (`-decision_function`):** `0.7705`

| Contamination | Flagged | Precision | Recall | F1-Score | FPR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 2,736 (3.3%) | 0.9119 | 0.0550 | 0.1038 | 0.0065 |
| 0.03 | 9,526 (11.6%) | 0.8953 | 0.1881 | 0.3109 | 0.0269 |
| 0.05 | 13,068 (15.9%) | 0.8506 | 0.2452 | 0.3807 | 0.0528 |
| 0.10 | 21,912 (26.6%) | 0.7761 | 0.3751 | 0.5058 | 0.1326 |
| 0.15 | 31,169 (37.9%) | 0.7523 | 0.5173 | 0.6130 | 0.2087 |

## Failure Mode Analysis (contamination=0.03)

- **False Negatives (Missed Attacks):** `36,803` (14,119 / 38.4% low-and-slow within `|z| <= 1.0`)
- **False Positives (Benign Alerts):** `997` (661 / 66.3% benign bursts `>= +2.0σ`)

## Top 5 Flagged Flows

### #1 — Flow `10154`

- **Anomaly Score:** `-0.117987` | **True Label:** `ATTACK` (1)
- **Forensic Summary:** Flagged primarily due to elevated flow duration (`dur`, +12.1σ, SHAP -1.149), elevated source-to-destination packet count (`spkts`, +20.3σ, SHAP -0.926), and elevated destination packets retransmitted or dropped (`dloss`, +80.6σ, SHAP -0.921).

| Feature | Description | Z-Score | SHAP Value |
| :--- | :--- | ---: | ---: |
| `dur` | flow duration | +12.13σ | -1.1490 |
| `spkts` | source-to-destination packet count | +20.25σ | -0.9263 |
| `dloss` | destination packets retransmitted or dropped | +80.60σ | -0.9206 |

### #2 — Flow `35212`

- **Anomaly Score:** `-0.103798` | **True Label:** `NORMAL` (0)
- **Forensic Summary:** Flagged primarily due to elevated flow duration (`dur`, +7.9σ, SHAP -1.252), elevated destination packets retransmitted or dropped (`dloss`, +7.2σ, SHAP -1.018), and elevated destination-to-source byte volume (`dbytes`, +7.5σ, SHAP -0.990).

| Feature | Description | Z-Score | SHAP Value |
| :--- | :--- | ---: | ---: |
| `dur` | flow duration | +7.85σ | -1.2519 |
| `dloss` | destination packets retransmitted or dropped | +7.23σ | -1.0182 |
| `dbytes` | destination-to-source byte volume | +7.55σ | -0.9902 |

### #3 — Flow `46635`

- **Anomaly Score:** `-0.102606` | **True Label:** `ATTACK` (1)
- **Forensic Summary:** Flagged primarily due to elevated flow duration (`dur`, +8.0σ, SHAP -1.078), elevated destination packets retransmitted or dropped (`dloss`, +31.5σ, SHAP -0.998), and elevated destination-to-source byte volume (`dbytes`, +30.2σ, SHAP -0.930).

| Feature | Description | Z-Score | SHAP Value |
| :--- | :--- | ---: | ---: |
| `dur` | flow duration | +8.04σ | -1.0784 |
| `dloss` | destination packets retransmitted or dropped | +31.45σ | -0.9978 |
| `dbytes` | destination-to-source byte volume | +30.16σ | -0.9296 |

### #4 — Flow `52431`

- **Anomaly Score:** `-0.098794` | **True Label:** `ATTACK` (1)
- **Forensic Summary:** Flagged primarily due to elevated flow duration (`dur`, +12.1σ, SHAP -1.531), elevated source-to-destination byte volume (`sbytes`, +5.7σ, SHAP -0.960), and elevated destination jitter (`djit`, +2.6σ, SHAP -0.925).

| Feature | Description | Z-Score | SHAP Value |
| :--- | :--- | ---: | ---: |
| `dur` | flow duration | +12.13σ | -1.5313 |
| `sbytes` | source-to-destination byte volume | +5.74σ | -0.9603 |
| `djit` | destination jitter | +2.57σ | -0.9250 |

### #5 — Flow `10554`

- **Anomaly Score:** `-0.098143` | **True Label:** `ATTACK` (1)
- **Forensic Summary:** Flagged primarily due to elevated flow duration (`dur`, +12.1σ, SHAP -1.270), elevated destination packets retransmitted or dropped (`dloss`, +110.2σ, SHAP -1.106), and elevated destination-to-source byte volume (`dbytes`, +104.0σ, SHAP -1.019).

| Feature | Description | Z-Score | SHAP Value |
| :--- | :--- | ---: | ---: |
| `dur` | flow duration | +12.13σ | -1.2695 |
| `dloss` | destination packets retransmitted or dropped | +110.24σ | -1.1062 |
| `dbytes` | destination-to-source byte volume | +104.01σ | -1.0194 |
