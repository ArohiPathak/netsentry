# NetSentry

**Explainable Unsupervised Network Anomaly Detection & Forensic Reporting**

NetSentry detects anomalous network flows using Isolation Forest without requiring labeled attack signatures during training, then explains *why* each flow was flagged using SHAP feature attributions and statistical z-scores.

---

## Features

* **Unsupervised Anomaly Detection:** Scores network flow telemetry (`UNSW-NB15` / `CIC-IDS2017`) using Isolation Forest.
* **Per-Flow Explainability:** Combines `shap.TreeExplainer` attributions with feature z-scores to generate plain-English forensic summaries.
* **Threshold Benchmarking & Failure Profiling:** Sweeps contamination thresholds (`Precision`, `Recall`, `F1`, `FPR`, `ROC-AUC`) and automatically profiles low-and-slow false negatives vs. benign heavy-burst false positives.
* **Unified CLI & Exports:** Outputs aligned terminal forensic tables and exports `.md` or `.json` reports.

---


## Benchmark Results (UNSW-NB15)

Evaluated on **82,332 test flows** (**ROC-AUC: `0.7705`**):

| Contamination | Flagged Flows | Precision | Recall | F1-Score | FPR |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.01` | 2,736 (3.3%) | 0.9119 | 0.0550 | 0.1038 | 0.0065 |
| `0.03` | 9,526 (11.6%) | 0.8953 | 0.1881 | 0.3109 | 0.0269 |
| `0.05` | 13,068 (15.9%) | 0.8506 | 0.2452 | 0.3807 | 0.0528 |
| `0.10` | 21,912 (26.6%) | 0.7761 | 0.3751 | 0.5058 | 0.1326 |
| `0.15` | 31,169 (37.9%) | 0.7523 | 0.5173 | 0.6130 | 0.2087 |

### Key Failure Modes (`contamination = 0.03`)

* **False Negatives (36,803 flows):** **38.4%** (`14,119` flows) match a low-and-slow stealth profile ($|z| \le 1.0$ across `dur`, `sbytes`, `dbytes`, `spkts`, `dpkts`, `rate`), causing 100% miss rates on **Backdoor** and **Shellcode** and 99.9% on **Reconnaissance**.
* **False Positives (997 flows):** **66.3%** (`661` flows) are benign heavy bursts ($\ge +2.0\sigma$), driven by elevated `dbytes` ($+2.12\sigma$ vs. $-0.15\sigma$ baseline) and `dur` ($+1.64\sigma$ vs. $-0.05\sigma$ baseline).

---

## Tech Stack

Python 3.10+ · `scikit-learn` · `shap` · `pandas` · `numpy`

## Usage

```bash
pip install -r requirements.txt

# Run detection, explain top 5 flagged flows, and benchmark thresholds
python main.py --data data --contamination 0.03 --top-k 5 --evaluate --export outputs/forensic_report.md

---