# End-to-End Transaction Fraud Detection System (V2.0)

**Multi-Model Intelligence • Multi-Signal Alerting • Human-in-the-Loop (HITL) • Self-Healing Retraining**

A production-style, point-in-time correct transaction fraud detection platform built to detect fraudulent card-present and card-not-present transactions under extreme class imbalance (`0.8369%` fraud prevalence across `1,754,155` transactions), complete with a federated 4-model ML intelligence layer, rule + ML signal fusion, live Human-in-the-Loop (HITL) decisioning via SMTP & web console, continuous self-healing retraining, and multi-cloud reference architectures (AWS, Azure, GCP).

![End-to-End Transaction Fraud Detection System Architecture](Architecture/Main%20Architecture.png)

---

## Table of Contents

1. [Key Highlights & Performance Summary](#key-highlights--performance-summary)
2. [Tech Stack](#tech-stack)
3. [System & Technical Architecture](#system--technical-architecture)
4. [Cloud Reference Architectures (AWS, Azure, GCP)](#cloud-reference-architectures-aws-azure-gcp)
5. [All Supported Use Cases](#all-supported-use-cases)
6. [Dataset & 109-Feature Engineering Pipeline](#dataset--109-feature-engineering-pipeline)
7. [Model Evolution & Evaluation Metrics](#model-evolution--evaluation-metrics)
8. [Repository Structure](#repository-structure)
9. [Getting Started & Reproduction Guide](#getting-started--reproduction-guide)
10. [Reports, Dashboards & Presentations](#reports-dashboards--presentations)

---

## Key Highlights & Performance Summary

| Dimension | Verified Result |
|---|---|
| **Dataset Scale** | `1,754,155` transactions (183 days), `4,990` customers, `10,000` terminals (`0.8369%` fraud rate) |
| **Feature Engineering** | `109` point-in-time features across `13` families (zero temporal or label leakage — 6/6 audit checks passed) |
| **Stage 3 Ensemble (Test Set)** | **PR-AUC `0.7462`**, **ROC-AUC `0.8897`**, **Precision `83.37%`**, **Recall `71.85%`**, **F1 `0.7718`** |
| **Precision @ Top-100 Alerts** | **`99.00%`** (99 of top 100 highest-risk alerts are confirmed fraud) |
| **3-Tier Financial Impact** | **`91.27%` dollar recovery** (`$273,504.62` saved out of `$299,672.13` exposure; `89.5%` net loss reduction) |
| **Effective Recall (Combined)** | **`79.06%`** (`1,842` / `2,330` test frauds stopped via Auto-Decline + Step-Up OTP) |
| **Self-Healing Retraining Loop** | Verified auto-retrain boosted Test PR-AUC from `0.7462` → **`0.7668`** (`+0.0206`), Precision `85.51%`, Recall `73.18%` |

---

## Tech Stack

| Architecture Layer | Technologies & Libraries |
|---|---|
| **Data Ingestion & Storage** | Python, Polars, Pandas, PyArrow, Apache Parquet, Pickle, JSONL |
| **Validation & Leakage Governance** | Custom 13-Check Polars/Pandas Data Quality Validator, 6-Point Leakage Audit Engine, YAML Config (`PyYAML`) |
| **Feature Engineering** | Polars vectorized window aggregations (`closed='left'`), NumPy (`searchsorted` windowing), Bipartite Graph degree metrics |
| **Multi-Model Intelligence** | LightGBM (leaf-wise GBDT), XGBoost (depth-wise histogram GBDT), Scikit-Learn (`PR-AUC`, `ROC-AUC`, `Brier`, `F1`) |
| **Alerts & Signal Processing** | Custom `AlertEngine` (heuristic + ML alerts), `SignalProcessingAggregator` (weighted fusion + multi-model synergy bonus) |
| **Decisioning & Routing** | 3-Tier `FraudDecisionPolicy` (`AUTO_DECLINE`, `STEP_UP_CHALLENGE`, `HUMAN_ANALYST_REVIEW`, `AUTO_APPROVE`) |
| **Human-in-the-Loop (HITL) & Messaging** | Python `http.server` (`ThreadingHTTPServer` live dashboard at `:8080`), `smtplib` + `email.mime` (TLS SMTP HTML alerts with 1-click action buttons) |
| **Drift Audit & Visualization** | SciPy (Wasserstein distance, Jensen-Shannon divergence), Population Stability Index (PSI), Matplotlib, ReportLab (PDF reports) |

---

## System & Technical Architecture

The system follows an **8-layer closed-loop architecture**:

```mermaid
flowchart LR
    L1["1. Data Sources &<br>Live Stream Simulator"] --> L2["2. Ingestion, Validation<br>& Chronological Split<br>(Polars + Parquet)"]
    L2 --> L3["3. Feature Pipeline<br>(109 Point-in-Time Features,<br>6-Point Leakage Audit)"]
    L3 --> L4["4. Multi-Model<br>Intelligence Layer<br>(4 Specialized Models)"]
    L4 --> L5["5. Alert Engine &<br>Signal Processing<br>(Fusion + Synergy Bonus)"]
    L5 --> L6["6. Decision &<br>3-Tier Routing Policy"]
    L6 --> L7["7. Human-in-the-Loop<br>(Live Dashboard +<br>Interactive SMTP Alerts)"]
    L7 --> L8["8. Continuous Retraining<br>& Champion-Challenger<br>Hot-Swap"]
    L8 -->|Self-Healing Feedback Loop| L4
```

### Layer-by-Layer Breakdown

1. **Data Sources & Ingestion (`data.py`, `fraud_detection/data/loader.py`, `live_stream_simulator.py`)**:
   - Consolidates 183 daily transaction pickle logs (`2018-04-01` to `2018-09-30`) into unified Parquet storage and simulates real-time payment event streams (`live_stream_feed.jsonl`).
2. **Data Validation & Chronological Splitting (`validator.py`, `splitter.py`)**:
   - Executes a **13-point automated data quality audit** (schema, types, zero nulls, zero duplicate `TRANSACTION_ID`s, datetime monotonicity, scenario distributions).
   - Partitions data **strictly chronologically** (`70%` Train / `15%` Validation / `15%` Test) with non-overlapping timestamps.
3. **Point-in-Time Feature Engineering & Leakage Audit (`fraud_detection/features/`, `leakage_audit.py`)**:
   - Transforms 9 raw columns into **109 leak-free features across 13 families**, enforced via `closed='left'` rolling windows and verified by a **6-point leakage audit** (no target/scenario/entity-ID columns in `X`, cold-start zero-history verification, zero temporal overlap).
4. **Multi-Model Intelligence Layer (`multi_model_system.py`, `ensemble_model.py`, `baseline_model.py`)**:
   - **Model 1 — Amount Specialist**: LightGBM trained on `21` monetary anomaly & spend deviation features.
   - **Model 2 — Terminal Specialist**: XGBoost trained on `35` terminal profile, lagged risk & network graph features.
   - **Model 3 — Velocity Specialist**: LightGBM trained on `29` short-burst velocity & cadence acceleration features.
   - **Model 4 — Global Ensemble**: Heterogeneous **LightGBM (`65%`) + XGBoost (`35%`)** trained across all `109` features (blend weights tuned via validation-set grid search optimizing PR-AUC).
5. **Alerts & Signal Processing Layer (`alert_engine.py`, `aggregator.py`)**:
   - `AlertEngine` evaluates 5 deterministic heuristic rules (`RULE_001`–`RULE_005`) plus 4 calibrated ML model signal thresholds (`MODEL_001`–`MODEL_004`), emitting structured `Alert` objects.
   - `SignalProcessingAggregator` fuses multi-model probabilities (`w1=0.20`, `w2=0.25`, `w3=0.20`, `w4=0.35`) with weighted rule severities and a **compounding synergy bonus** (`+12` for 2 models, `+20` for 3 models, `+30` for 4 models agreeing) into a `0–100` composite risk score and an `AggregatedFeedbackPackage`.
6. **3-Tier Decision & Routing Engine (`decision_policy.py`, `aggregator.py`)**:
   - Routes transactions into **Auto-Approve** (frictionless), **Human Analyst Review**, **Step-Up Challenge** (SMS OTP / 3D-Secure), or **Auto-Decline** (hard block) to optimize dollar recovery against customer friction cost.
7. **Human-in-the-Loop (HITL) Collaboration (`decision_server.py`, `hitl_engine.py`, `notification_service.py`)**:
   - Includes an `AIReviewerComponent` that drafts recommendations (`CONFIRM_FRAUD`, `REQUEST_OTP`, `APPROVE_LEGITIMATE`) with rationale.
   - Dispatches interactive HTML investigation emails via SMTP (port `587` TLS) containing 1-click action buttons wired to the local **Operations Dashboard** (`http://localhost:8080`).
   - Sends downstream decision notifications to the cardholder and records analyst verdicts as labeled ground truth (`hitl_ground_truth_feedback.jsonl`).
8. **Continuous Retraining & Self-Healing Loop (`retraining_trigger.py`)**:
   - Monitors the HITL feedback store; once a batch threshold is reached (or manually triggered from the dashboard), appends verified transactions to the training partition, refits `MultiModelFraudSystem`, evaluates against the validation/test benchmark, and hot-swaps `multi_model_system.pkl` only if PR-AUC is non-regressing (`retraining_audit_history.json`).

---

## Cloud Reference Architectures (AWS, Azure, GCP)

Production deployment blueprints for all three major cloud providers are included in [`Architecture/`](Architecture/):

<details>
<summary><strong>1. AWS Reference Architecture</strong> — Kinesis, S3/Delta Lake, SageMaker, Step Functions, Amazon A2I, Pinpoint/SES</summary>

![AWS Fraud Detection Architecture](Architecture/AWS%20Fraud.png)

- **Streaming & Batch Ingestion**: Amazon Kinesis (real-time `<1s` feed) + AWS Glue / EMR writing Bronze/Silver/Gold tables to S3 + Delta Lake / Apache Hudi.
- **Detection Engine**: AWS Lambda (deterministic rules) + Amazon SageMaker Inference Endpoints & SageMaker Pipelines (ML scoring & retraining).
- **Signal Correlation & HITL**: Amazon SNS + AWS Step Functions aggregating alerts into Amazon A2I (Augmented AI) + Human Fraud Analyst Portal.
- **Action & Audit**: Amazon Pinpoint / SES (SMS, push, email decisions) + CloudWatch / CloudTrail feeding the continuous retraining loop.

</details>

<details>
<summary><strong>2. Azure Reference Architecture</strong> — Event Hubs, ADLS Gen2, Azure ML, Logic Apps, Communication Services</summary>

![Azure Fraud Detection Architecture](Architecture/Azure%20Fraud.png)

- **Streaming & Batch Ingestion**: Azure Event Hubs + Azure Data Factory / Synapse writing to ADLS Gen2 + Delta Lake.
- **Detection Engine**: Azure Functions (rule engine) + Azure Machine Learning Online Endpoints & Pipelines.
- **Signal Correlation & HITL**: Azure Event Grid + Logic Apps / Synapse Pipelines orchestrating the Managed HITL Review Interface.
- **Action & Audit**: Azure Communication Services & Notification Hubs + Azure Monitor feeding back into the retraining pipeline.

</details>

<details>
<summary><strong>3. GCP Reference Architecture</strong> — Pub/Sub, Dataflow/Dataproc, BigQuery, Vertex AI, Cloud Composer, FCM</summary>

![GCP Fraud Detection Architecture](Architecture/GCP%20Fraud.png)

- **Streaming & Batch Ingestion**: GCP Pub/Sub + Dataflow / Dataproc writing to BigQuery + GCS (Delta Lake / Apache Iceberg).
- **Detection Engine**: Vertex AI Online Endpoints (rules + probabilistic ML scoring) + Vertex AI Pipelines (model retraining).
- **Signal Correlation & HITL**: Cloud Composer + Cloud Tasks orchestrating a custom HITL Portal on GKE / Cloud Run.
- **Action & Audit**: Firebase Cloud Messaging (FCM) & Pub/Sub + Cloud Logging / Audit Logs closing the feedback loop.

</details>

---

## All Supported Use Cases

| # | Use Case | Description & Key Mechanism | Primary Module / Script |
|---|---|---|---|
| **1** | **Outlier High-Amount Fraud Detection (Scenario 1)** | Detects unusually large single transactions (`> $220` or high `amount_vs_customer_median` Z-score/percentile) via Amount Specialist (`Model 1`) and `RULE_001` / `RULE_002`. | `anomaly_features.py`, `multi_model_system.py` |
| **2** | **Compromised POS Terminal Detection (Scenario 2)** | Identifies normal-looking cardholder purchases at compromised physical POS terminals using **7-day lagged terminal chargeback risk** (`terminal_fraud_risk_7d_lag7`, `14d_lag7`, `28d_lag7`) and Terminal Specialist (`Model 2`), lifting Scenario 2 recall from `0.27%` to `67.11%` (baseline) and PR-AUC to `0.6508` (ensemble). | `terminal_features.py`, `alert_engine.py` |
| **3** | **Account Takeover & Phishing Velocity Bursts (Scenario 3)** | Captures 3× spending surges and rapid-fire card testing across 1m/5m/15m/30m/1h windows (`customer_velocity_acceleration`, `customer_spend_burst_ratio`) via Velocity Specialist (`Model 3`), achieving `83.14%` recall and `0.8045` PR-AUC. | `velocity_features.py`, `recency_features.py` |
| **4** | **Multi-Model Consensus & Alert Compression** | Correlates heuristic rule alerts and 4 specialist ML model signals into unified `AggregatedFeedbackPackage` payloads with compounding synergy bonuses, reducing alert fatigue across `51,596` atomic alerts on the test set. | `alert_engine.py`, `aggregator.py`, `run_signal_processing.py` |
| **5** | **Cost-Optimized 3-Tier Payment Routing** | Balances fraud loss against customer friction (`$15` false decline cost vs `$0.10` OTP challenge cost), auto-approving `97.73%` of volume frictionlessly while recovering `91.27%` of fraud dollars (`$273,504.62` saved). | `decision_policy.py`, `train_ensemble.py` |
| **6** | **Real-Time Transaction Stream Simulation** | Simulates live incoming payment events, scores each transaction across all 4 models in real time, logs stream telemetry (`live_stream_feed.jsonl`), and dispatches instant alerts on high-risk events. | `live_stream_simulator.py` |
| **7** | **Interactive Human-in-the-Loop (HITL) Operations Console** | Pure-Python web console (`http://localhost:8080`) + live SMTP HTML alert emails with **1-click action buttons** (`Confirm Fraud & Block`, `Approve Legitimate`, `Request Step-Up OTP`) that immediately trigger customer notices and log analyst ground truth. | `decision_server.py`, `hitl_engine.py`, `notification_service.py` |
| **8** | **Automated Self-Healing Continuous Retraining** | Watches analyst-verified feedback in `hitl_ground_truth_feedback.jsonl` and triggers champion-challenger retraining, hot-swapping production models only when PR-AUC improves or remains non-regressing. | `retraining_trigger.py` |
| **9** | **Point-in-Time Leakage & Temporal Drift Auditing** | Enforces strict `closed='left'` windowing with a 6-check leakage audit and computes Population Stability Index (PSI), KS-stat, Wasserstein distance, and JS-divergence across Train/Val/Test (`78%` of features PSI `< 0.10`; PR-AUC generalization gap only `+0.0138`). | `leakage_audit.py`, `calculate_divergence.py` |
| **10** | **Executive & Compliance Reporting** | Generates multi-panel Matplotlib dashboards, ranked 109-feature importance tables, and publication-grade PDF technical system reports. | `generate_comprehensive_report.py`, `generate_ensemble_plots.py`, `generate_signal_processing_plots.py` |

---

## Dataset & 109-Feature Engineering Pipeline

- **Source**: Simulated card transaction dataset (183 daily files, April 1 – September 30, 2018), `1,754,155` transactions, `9` raw columns (`TRANSACTION_ID`, `TX_DATETIME`, `CUSTOMER_ID`, `TERMINAL_ID`, `TX_AMOUNT`, `TX_TIME_SECONDS`, `TX_TIME_DAYS`, `TX_FRAUD`, `TX_FRAUD_SCENARIO`).
- **Chronological Partitioning**:
  - **Train (`70%`)**: `1,227,249` rows (Apr 1 – Aug 7, 2018) | `9,992` frauds (`0.8142%`)
  - **Validation (`15%`)**: `263,832` rows (Aug 7 – Sep 3, 2018) | `2,359` frauds (`0.8941%`)
  - **Test (`15%`)**: `263,074` rows (Sep 3 – Sep 30, 2018) | `2,330` frauds (`0.8857%`)
- **13 Feature Families (`109` features total)**:
  1. `Transaction` (9) — raw/log amount and calendar decompositions
  2. `Customer` (21) — rolling counts, sums, averages, medians, min/max, unique terminals (`1h`–`30d`)
  3. `Velocity` (9) — micro-burst counts/sums (`1m`, `5m`, `15m`, `30m`, `1h`) & burst ratios
  4. `Recency` (6) — inter-transaction gaps, lifetime frequency, cadence variability
  5. `Terminal` (21) — merchant volume, ticket-size distribution, unique cardholders (`1h`–`30d`)
  6. `TerminalRisk` (4) — **7-day lagged chargeback fraud rates & counts** (`[t-14d, t-7d]`, `[t-21d, t-7d]`, `[t-35d, t-7d]`)
  7. `Relationship` (9) — cardholder-merchant pair tenure, count, spend, primary terminal ratio
  8. `Temporal` (6) — customer habitual hour-of-day and day-of-week anomaly flags
  9. `Anomaly` (9) — amount vs customer/terminal avg/median/max, Z-scores, empirical percentiles
  10. `Graph` (5) — bipartite customer–terminal degree and concentration metrics
  11. `CrossRiskInteraction` (2) — `amount_anomaly_x_terminal_risk`, `new_customer_on_risky_terminal`
  12. `TurnoverAndVelocity` (6) — terminal visitor churn (`24h`, `7d`), second-derivative velocity acceleration, spend burst ratios
  13. `TerminalRiskFlags` (2) — binary high-risk terminal indicators (`> 5%` lagged fraud rate)

---

## Model Evolution & Evaluation Metrics

| Stage | Features | Architecture | Test PR-AUC | Precision | Recall | F1-Score | Scenario 2 Recall |
|---|---|---|---|---|---|---|---|
| **Stage 1 Baseline** | 95 | LightGBM | `0.2654` | `64.89%` | `31.89%` | `0.4276` | `0.27%` |
| **Stage 2 Enhanced** | 99 | LightGBM (+Lagged Terminal Risk) | `0.5448` | `69.85%` | `72.88%` | `0.7133` | `67.11%` |
| **Stage 3 Ensemble** | 109 | LightGBM (65%) + XGBoost (35%) | **`0.7462`** | **`83.37%`** | `71.85%` | **`0.7718`** | `65.31%` (PR-AUC `0.6508`) |
| **Post-HITL Retrain** | 109 | Self-Healing `MultiModelFraudSystem` | **`0.7668`** | **`85.51%`** | **`73.18%`** | — | — |

---

## Repository Structure

```text
Transaction Fraud/
├── README.md                                  # Project overview, architecture & use cases
├── .gitignore                                 # Excludes raw datasets, large parquets & runtime logs
├── Architecture/
│   ├── Main Architecture.png                  # 8-layer End-to-End Architecture diagram (V2.0)
│   ├── AWS Fraud.png                          # AWS Cloud Reference Architecture
│   ├── Azure Fraud.png                        # Azure Cloud Reference Architecture
│   └── GCP Fraud.png                          # GCP Cloud Reference Architecture
└── Transaction Fraud Code/
    ├── Presentation/
    │   ├── Fraud_Detection_Final.pptx
    │   ├── KiE_Square_Fraud_Detection_Executive_Presentation_10_Slides.pptx
    │   └── KiE_Square_Transaction_Fraud_Detection_Architecture.pptx
    └── Transaction Fraud/
        ├── requirements.txt                   # Python dependencies
        ├── .env.example                       # SMTP & notification environment template
        ├── data.py                            # Consolidates 183 daily .pkl files into unified dataset
        ├── check_results.py                   # Artifact & leakage integrity verifier
        ├── view_output.py                     # Console evaluation dashboard
        ├── calculate_divergence.py            # Train-Val-Test PSI / KS / Wasserstein / JSD audit
        ├── calculate_all_feature_importances.py
        ├── generate_ensemble_plots.py
        ├── generate_signal_processing_plots.py
        ├── project_report.md                  # Detailed technical report
        ├── Fraud_Detection_Report.pdf
        ├── Fraud_Detection_Comprehensive_System_Report.pdf
        ├── fraud_detection/
        │   ├── config/                        # feature_config.yaml & path loader
        │   ├── data/                          # loader.py, validator.py, splitter.py
        │   ├── features/                      # 109-feature modular pipeline (10 modules)
        │   ├── leakage/                       # leakage_audit.py (6-point audit)
        │   ├── models/                        # baseline_model.py, ensemble_model.py, multi_model_system.py, decision_policy.py
        │   ├── alerts/                        # alert_engine.py, alert_types.py
        │   ├── signal_processing/             # aggregator.py
        │   ├── hitl/                          # decision_server.py, hitl_engine.py, retraining_trigger.py
        │   ├── messaging/                     # notification_service.py (SMTP HTML/plain alerts)
        │   ├── evaluation/                    # scenario_evaluator.py, feature_report.py
        │   └── scripts/                       # CLI entrypoints & simulators
        └── data/
            └── processed/                     # Metrics JSONs, CSVs, feature metadata, trained multi_model_system.pkl & plots/
```

---

## Getting Started & Reproduction Guide

### 1. Environment Setup

```bash
cd "Transaction Fraud Code/Transaction Fraud"
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For live SMTP email alerts and the HITL console, configure environment variables (see [`.env.example`](Transaction%20Fraud%20Code/Transaction%20Fraud/.env.example)):

```bash
# PowerShell example
$env:SMTP_HOST = "smtp.gmail.com"
$env:SMTP_PORT = "587"
$env:SMTP_USER = "your-email@gmail.com"
$env:SMTP_PASS = "your-app-password"
```

> [!NOTE]
> Raw datasets (`Raw Data/*.csv`, `2018-*.pkl`) and generated feature matrices (`*.parquet`, `>50–470 MB`) are excluded from Git via `.gitignore` to comply with GitHub file size limits. Place the 183 daily `2018-*.pkl` files in `Transaction Fraud Code/Transaction Fraud/data/` to rebuild the Parquet datasets from scratch.

### 2. Run the Full ML & Signal Processing Pipeline

```bash
# Step 1: Consolidate daily pickle files into unified dataset
python data.py

# Step 2: Validate data, split chronologically, build 109 features & run leakage audit
python -m fraud_detection.scripts.build_features

# Step 3: Train Stage 2 baseline LightGBM
python -m fraud_detection.scripts.train_baseline

# Step 4: Train Stage 3 LightGBM + XGBoost ensemble & evaluate 3-tier decision policy
python -m fraud_detection.scripts.train_ensemble

# Step 5: Train/score 4-model intelligence system & run Alert + Signal Processing aggregator
python -m fraud_detection.scripts.run_signal_processing

# Step 6: Run drift audit, feature importance analysis & generate plots
python calculate_divergence.py
python calculate_all_feature_importances.py
python generate_ensemble_plots.py
python generate_signal_processing_plots.py
```

### 3. Run Live HITL Console & Stream Simulation

```bash
# Launch the interactive Fraud Operations Dashboard at http://localhost:8080
python -m fraud_detection.hitl.decision_server

# In another terminal: run offline HITL simulation or live transaction stream simulator
python -m fraud_detection.scripts.run_hitl_simulation
python -m fraud_detection.scripts.live_stream_simulator
```

---

## Reports, Dashboards & Presentations

- **Technical Reports**:
  - [`project_report.md`](Transaction%20Fraud%20Code/Transaction%20Fraud/project_report.md)
  - [`Fraud_Detection_Comprehensive_System_Report.pdf`](Transaction%20Fraud%20Code/Transaction%20Fraud/Fraud_Detection_Comprehensive_System_Report.pdf)
  - [`Fraud_Detection_Report.pdf`](Transaction%20Fraud%20Code/Transaction%20Fraud/Fraud_Detection_Report.pdf)
- **Executive Decks**:
  - [`Fraud_Detection_Final.pptx`](Transaction%20Fraud%20Code/Presentation/Fraud_Detection_Final.pptx)
  - [`KiE_Square_Fraud_Detection_Executive_Presentation_10_Slides.pptx`](Transaction%20Fraud%20Code/Presentation/KiE_Square_Fraud_Detection_Executive_Presentation_10_Slides.pptx)
  - [`KiE_Square_Transaction_Fraud_Detection_Architecture.pptx`](Transaction%20Fraud%20Code/Presentation/KiE_Square_Transaction_Fraud_Detection_Architecture.pptx)
- **Generated Evaluation Dashboards** (`data/processed/plots/`):
  - `ensemble_and_policy_evaluation.png` — PR/ROC curves, confusion matrix, scenario recall & 3-tier financial impact
  - `alert_signal_processing_dashboard.png` — Multi-model alert correlation & risk score distribution
  - `train_test_divergence.png` — Feature PSI drift & train-test generalization gap
  - `feature_importance_distribution.png` — Top 25 features & gain breakdown across 13 families
  - `transaction_timeseries.png` — 183-day transaction volume, fraud rate & scenario trends
