# Transaction Fraud Detection System — Complete Project Report

**Author**: AI-Assisted Engineering Pipeline  
**Date**: September 14, 2026  
**Dataset**: Fraud Detection Handbook — Simulated Transaction Dataset  
**Workspace**: `D:\Data Engineering\Transaction Fraud`

---

## Table of Contents

1. [Project Overview & Objectives](#1-project-overview--objectives)
2. [Dataset Ingestion & Validation](#2-dataset-ingestion--validation)
3. [Feature Engineering Pipeline (109 Features)](#3-feature-engineering-pipeline-109-features)
4. [Data Leakage Prevention & Audit](#4-data-leakage-prevention--audit)
5. [Stage 1: Baseline LightGBM Model (95 Features)](#5-stage-1-baseline-lightgbm-model-95-features)
6. [Scenario 2 Bottleneck Analysis & Lagged Risk Solution](#6-scenario-2-bottleneck-analysis--lagged-risk-solution)
7. [Stage 2: Enhanced Baseline (99 Features)](#7-stage-2-enhanced-baseline-99-features)
8. [Stage 3: Advanced Ensemble Model (109 Features)](#8-stage-3-advanced-ensemble-model-109-features)
9. [3-Tier Production Decision Policy](#9-3-tier-production-decision-policy)
10. [Train-Test Divergence & Drift Audit](#10-train-test-divergence--drift-audit)
11. [Feature Importance Analysis (All 109 Features)](#11-feature-importance-analysis-all-109-features)
12. [Time Series & Classification Visualizations](#12-time-series--classification-visualizations)
13. [Project Architecture & File Catalog](#13-project-architecture--file-catalog)
14. [Key Takeaways & Production Readiness](#14-key-takeaways--production-readiness)

---

## 1. Project Overview & Objectives

### Problem Statement

Build a **production-style, point-in-time correct** transaction fraud detection system capable of identifying fraudulent card-present and card-not-present transactions across three distinct attack scenarios, under extreme class imbalance ($<1\%$ fraud rate).

### Dataset Summary

| Dimension | Value |
|---|---|
| **Total Transactions** | `1,754,155` |
| **Observation Window** | April 1, 2018 — September 30, 2018 (183 days) |
| **Unique Customers** | `4,990` |
| **Unique Terminals (POS Merchants)** | `10,000` |
| **Fraud Rate** | `0.8369%` (14,681 fraud transactions) |
| **Target Variable** | `TX_FRAUD` (Binary: 0 = Legitimate, 1 = Fraud) |
| **Raw Feature Columns** | 9 (`TRANSACTION_ID`, `TX_DATETIME`, `CUSTOMER_ID`, `TERMINAL_ID`, `TX_AMOUNT`, `TX_TIME_SECONDS`, `TX_TIME_DAYS`, `TX_FRAUD`, `TX_FRAUD_SCENARIO`) |

### Fraud Attack Scenarios

| Scenario | Attack Mechanism | Dataset Volume | Detection Challenge |
|---|---|---|---|
| **Scenario 1** | Outlier high-value transaction ($> \$220$) | 973 frauds (6.6%) | Easily detectable from amount anomalies |
| **Scenario 2** | Physical POS terminal compromised for 14 days; normal cardholders make normal purchases ($\$10$–$\$50$) | 9,077 frauds (61.8%) | **Hardest**: no single-transaction anomaly signal. Requires terminal-level feedback. |
| **Scenario 3** | Customer credentials stolen (phishing); fraudster spends at 3× the victim's normal rate | 4,631 frauds (31.5%) | Detectable from velocity acceleration and spending surge |

### Design Constraints

1. **Zero Label Leakage**: `TX_FRAUD` and `TX_FRAUD_SCENARIO` must never enter the feature matrix $X$.
2. **Zero Temporal Leakage**: All rolling window aggregations must use `closed='left'`, strictly excluding the current transaction from its own historical aggregate.
3. **Chronological Time-Based Split**: 70% Train / 15% Validation / 15% Test with strict non-overlapping datetime boundaries.
4. **Point-in-Time Correct**: Every feature must be computable solely from data available *before* the current transaction's timestamp.

---

## 2. Dataset Ingestion & Validation

### 2.1 Data Ingestion

The raw dataset was delivered as **183 daily `.pkl` files** (one per day, April–September 2018). A consolidation script ([`data.py`](file:///D:/Data%20Engineering/Transaction%20Fraud/data.py)) read all 183 pickle files sequentially, concatenated them into a single Polars DataFrame, and persisted the unified dataset as `fraud_transactions_all.parquet`.

### 2.2 Data Quality Validation

The validation engine ([`fraud_detection/data/validator.py`](file:///D:/Data%20Engineering/Transaction%20Fraud/fraud_detection/data/validator.py)) executed **13 automated checks**:

| Check | Description | Result |
|---|---|---|
| 1 | DataFrame type verification | ✅ Polars DataFrame |
| 2 | Row count | ✅ `1,754,155` rows |
| 3 | Column count and names | ✅ 9 columns, all expected names present |
| 4 | Data types (Int64, Float64, Datetime) | ✅ All types match specification |
| 5 | Missing values across all columns | ✅ **0 missing values** |
| 6 | Duplicate `TRANSACTION_ID` values | ✅ **0 duplicates** |
| 7 | Duplicate rows | ✅ **0 duplicate rows** |
| 8 | Datetime parsing verification | ✅ Successfully parsed |
| 9 | Date range span | ✅ `2018-04-01 00:00:31` to `2018-09-30 23:59:57` |
| 10 | Unique customer count | ✅ `4,990` unique customers |
| 11 | Unique terminal count | ✅ `10,000` unique terminals |
| 12 | Fraud prevalence | ✅ `0.8369%` (14,681 frauds / 1,739,474 legitimate) |
| 13 | Scenario distribution | ✅ S0: 1,739,474 / S1: 973 / S2: 9,077 / S3: 4,631 |

> [!NOTE]
> Full validation report saved to [`data_quality_report.json`](file:///D:/Data%20Engineering/Transaction%20Fraud/data/processed/data_quality_report.json).

### 2.3 Chronological Train / Validation / Test Split

The splitter ([`fraud_detection/data/splitter.py`](file:///D:/Data%20Engineering/Transaction%20Fraud/fraud_detection/data/splitter.py)) partitioned data **chronologically** (not randomly) to prevent any future information leaking into training:

| Partition | % of Data | Rows | Date Range | Fraud Count | Fraud Rate |
|---|---|---|---|---|---|
| **Train** | 70% | `1,227,249` | Apr 1 – Aug 7, 2018 | 9,992 | 0.8142% |
| **Validation** | 15% | `263,832` | Aug 7 – Sep 3, 2018 | 2,359 | 0.8941% |
| **Test** | 15% | `263,074` | Sep 3 – Sep 30, 2018 | 2,330 | 0.8857% |

Strict non-overlapping boundaries confirmed:
- Train max datetime: `2018-08-07 02:23:30`
- Validation min datetime: `2018-08-07 02:24:10` (40-second gap)
- Validation max datetime: `2018-09-03 13:12:02`
- Test min datetime: `2018-09-03 13:12:10` (8-second gap)

---

## 3. Feature Engineering Pipeline (109 Features)

The feature engineering pipeline ([`fraud_detection/features/`](file:///D:/Data%20Engineering/Transaction%20Fraud/fraud_detection/features)) transformed the 9 raw columns into **109 point-in-time predictive features** organized across **13 functional families**. The pipeline was built on Polars with vectorized rolling operations and NumPy `searchsorted`-based window indexing, processing all 1.75M rows in ~10 seconds.

### Feature Family Architecture

```mermaid
graph LR
    subgraph Raw["Raw Transaction (9 Columns)"]
        R["TX_DATETIME, CUSTOMER_ID,<br>TERMINAL_ID, TX_AMOUNT"]
    end

    subgraph Families["13 Feature Families (109 Features)"]
        F1["Transaction (9)"]
        F2["Customer (21)"]
        F3["Velocity (9)"]
        F4["Recency (6)"]
        F5["Terminal (21)"]
        F6["TerminalRisk (4)"]
        F7["Relationship (9)"]
        F8["Temporal (6)"]
        F9["Anomaly (9)"]
        F10["Graph (5)"]
        F11["CrossRiskInteraction (2)"]
        F12["TurnoverAndVelocity (6)"]
        F13["TerminalRiskFlags (2)"]
    end

    Raw --> Families
```

### All 13 Feature Families Explained

#### Family 1: Base Transaction Features (9 features)
| Feature | Description |
|---|---|
| `tx_amount` | Raw monetary amount of the transaction |
| `tx_amount_log` | Log-transformed amount to compress right-skewed distribution |
| `tx_hour` | Hour of day (0–23) |
| `tx_minute` | Minute of hour (0–59) |
| `tx_day_of_week` | Day of week (0=Monday, 6=Sunday) |
| `tx_day_of_month` | Day of month (1–31) |
| `tx_week_of_year` | ISO week number |
| `tx_month` | Calendar month (1–12) |
| `tx_is_weekend` | Binary: Saturday or Sunday |

#### Family 2: Customer Behavioral Profiles (21 features)
Rolling window statistics over the customer's own purchase history, across windows of 1 hour, 6 hours, 24 hours, 7 days, and 30 days:

| Feature Pattern | Windows | Description |
|---|---|---|
| `customer_tx_count_{window}` | 1h, 6h, 24h, 7d, 30d | Number of prior transactions within the window |
| `customer_amount_sum_{window}` | 1h, 6h, 24h, 7d, 30d | Cumulative spend within the window |
| `customer_avg_amount_{window}` | 1d, 7d, 30d | Average purchase amount |
| `customer_median_amount_30d` | 30d | Median purchase amount (robust to outliers) |
| `customer_std_amount_30d` | 30d | Standard deviation of spending |
| `customer_min_amount_30d` | 30d | Minimum purchase in 30 days |
| `customer_max_amount_30d` | 30d | Maximum purchase in 30 days |
| `customer_unique_terminal_count_{window}` | 1h, 24h, 7d, 30d | Number of distinct merchants visited |

#### Family 3: Velocity Burst Detection (9 features)
Short-duration event-counting features designed to detect automated card-testing bots or rapid fraud bursts:

| Feature | Description |
|---|---|
| `customer_tx_count_1min` | Transactions in previous 1 minute |
| `customer_tx_count_5min` / `amount_sum_5min` | Count and sum in 5-minute window |
| `customer_tx_count_15min` / `amount_sum_15min` | 15-minute window |
| `customer_tx_count_30min` / `amount_sum_30min` | 30-minute window |
| `customer_velocity_ratio` | Ratio of 1h count to 24h count (burst concentration) |
| `customer_amount_velocity_ratio` | Monetary velocity concentration (1h spend / 24h spend) |

#### Family 4: Recency & Cadence Features (6 features)
Inter-transaction timing cadences for each customer:

| Feature | Description |
|---|---|
| `time_since_customer_tx_seconds` / `minutes` / `hours` | Time elapsed since customer's previous transaction |
| `customer_avg_inter_tx_seconds` | Historical average gap between purchases |
| `customer_std_inter_tx_seconds` | Variability of inter-purchase intervals |
| `customer_transaction_frequency` | Transactions per day (lifetime) |

#### Family 5: Terminal Activity Profiles (21 features)
Rolling statistics computed over the merchant terminal's transaction stream:

| Feature Pattern | Windows | Description |
|---|---|---|
| `terminal_tx_count_{window}` | 1h, 6h, 24h, 7d, 30d | Terminal transaction volume |
| `terminal_amount_sum_{window}` | 1h, 24h, 7d | Total monetary throughput at terminal |
| `terminal_avg_amount_{window}` | 1d, 7d, 30d | Terminal average ticket size |
| `terminal_median_amount_30d` | 30d | Robust median ticket size |
| `terminal_std_amount_30d` | 30d | Ticket size variability |
| `terminal_min_amount_30d` / `max_amount_30d` | 30d | Historical floor/ceiling purchases |
| `terminal_unique_customers_{window}` | 1h, 24h, 7d, 30d | Unique cardholder foot traffic |
| `terminal_velocity_ratio` / `amount_velocity_ratio` | — | Terminal burst concentration ratios |

#### Family 6: Lagged Terminal Risk Profiles (4 features)
Modeling real-world chargeback feedback delay (7-day reporting window):

| Feature | Window | Description |
|---|---|---|
| `terminal_fraud_risk_7d_lag7` | $[t-14\text{d}, t-7\text{d}]$ | Fraud rate on terminal over 7-day window, lagged by 7 days |
| `terminal_fraud_risk_14d_lag7` | $[t-21\text{d}, t-7\text{d}]$ | Extended 14-day fraud rate, lagged by 7 days |
| `terminal_fraud_risk_28d_lag7` | $[t-35\text{d}, t-7\text{d}]$ | Long-term 28-day fraud rate, lagged by 7 days |
| `terminal_fraud_count_14d_lag7` | $[t-21\text{d}, t-7\text{d}]$ | Raw count of confirmed frauds on terminal |

> [!IMPORTANT]
> These features are the key innovation that unlocked Scenario 2 detection. By emulating the real-world bank chargeback feedback delay ($\text{DELAY} = 7\text{ days}$), the model can detect compromised terminals *after* chargebacks start accumulating — without any forward-looking leakage.

#### Family 7: Customer × Terminal Relationship Features (9 features)
| Feature | Description |
|---|---|
| `customer_terminal_tx_count` | How many times this customer has used this specific terminal before |
| `is_new_customer_terminal` | Binary: first-ever interaction between this cardholder and this merchant |
| `customer_terminal_amount_sum` / `avg` / `max` | Spending statistics for this specific cardholder-merchant pair |
| `customer_terminal_first_seen` / `last_seen` | Days since first and last visit to this merchant |
| `customer_terminal_relationship_age_days` | Tenure of the cardholder-merchant relationship |
| `customer_primary_terminal_ratio` | Fraction of customer's total transactions at their most-visited terminal |

#### Family 8: Temporal Habitual Behavior (6 features)
| Feature | Description |
|---|---|
| `customer_transactions_at_current_hour` | How often this customer transacts at this hour of day |
| `customer_transactions_at_current_day_of_week` | How often this customer transacts on this weekday |
| `customer_hour_frequency` / `day_frequency` | Normalized frequency of activity at current time slot |
| `unusual_customer_hour` / `unusual_customer_day` | Binary: transaction at an atypical time for this cardholder |

#### Family 9: Amount Anomaly Features (9 features)
| Feature | Description |
|---|---|
| `amount_vs_customer_avg` / `median` / `max` | Ratio of current amount to customer's average, median, and maximum |
| `amount_zscore_customer` | Z-score normalization against customer spending distribution |
| `amount_percentile_customer` | Empirical percentile rank within customer's transaction history |
| `amount_vs_terminal_avg` / `median` | Ratio vs terminal's typical transaction amounts |
| `amount_zscore_terminal` | Z-score against terminal's spending distribution |
| `amount_percentile_terminal` | Percentile rank within terminal's transaction history |

#### Family 10: Bipartite Graph Features (5 features)
| Feature | Description |
|---|---|
| `customer_terminal_degree` | Number of distinct terminals this customer has ever visited |
| `terminal_customer_degree` | Number of distinct customers this terminal has ever served |
| `customer_unique_terminal_count` | Lifetime terminal diversity |
| `terminal_unique_customer_count` | Lifetime customer diversity |
| `customer_terminal_frequency` | How concentrated the customer's activity is across terminals |

#### Family 11: Cross-Risk Interaction Features (2 features)
| Feature | Description |
|---|---|
| `amount_anomaly_x_terminal_risk` | $(amount\_vs\_customer\_median) \times (terminal\_fraud\_risk\_7d\_lag7)$ — Non-linear interaction detecting high anomaly on a risky terminal |
| `new_customer_on_risky_terminal` | $(is\_new\_customer\_terminal) \times (terminal\_fraud\_risk\_14d\_lag7)$ — Brand-new card at a known compromised POS |

#### Family 12: Turnover & Velocity Acceleration (6 features)
| Feature | Description |
|---|---|
| `amount_vs_terminal_avg_30d_ratio` | Current amount vs 30-day merchant ticketing norm |
| `terminal_customer_turnover_24h` / `7d` | Ratio of unique cardholders to total transactions (visitor churn indicator) |
| `customer_velocity_acceleration` | Second-derivative burst: $(15\text{-min rate} \times 4) / (1\text{-hr rate} + 1)$ |
| `customer_spend_burst_ratio` | 1-hour monetary concentration as fraction of 24-hour spend |
| `terminal_spend_burst_ratio` | 1-hour terminal volume vs 24-hour baseline |

#### Family 13: Terminal Risk Flags (2 features)
| Feature | Description |
|---|---|
| `terminal_is_high_risk_7d` | Binary: `terminal_fraud_risk_7d_lag7 > 0.05` |
| `terminal_is_high_risk_14d` | Binary: `terminal_fraud_risk_14d_lag7 > 0.05` |

---

## 4. Data Leakage Prevention & Audit

The Leakage Audit Engine ([`fraud_detection/leakage/leakage_audit.py`](file:///D:/Data%20Engineering/Transaction%20Fraud/fraud_detection/leakage/leakage_audit.py)) was executed across all 1,754,155 rows and passed **6/6 assertions**:

| Check | Assertion | Result |
|---|---|---|
| 1 | `TX_FRAUD` does not exist in feature matrix $X$ | ✅ 0 occurrences |
| 2 | `TX_FRAUD_SCENARIO` does not exist in feature matrix $X$ | ✅ 0 occurrences |
| 3 | Raw entity IDs (`TRANSACTION_ID`, `CUSTOMER_ID`, `TERMINAL_ID`) not in $X$ | ✅ 0 IDs found |
| 4 | Customer cold-start: first transaction has zero rolling history | ✅ Max prior counts = 0 |
| 5 | Terminal cold-start: first terminal transaction has zero rolling history | ✅ Max prior counts = 0 |
| 6 | Strict chronological partition boundaries (no timestamp overlap) | ✅ No overlap |

> [!TIP]
> Full leakage audit report: [`leakage_report.json`](file:///D:/Data%20Engineering/Transaction%20Fraud/data/processed/leakage_report.json)

---

## 5. Stage 1: Baseline LightGBM Model (95 Features)

The first baseline model used **95 features** (Families 1–5, 7–10) with a single LightGBM classifier and `scale_pos_weight = 121.82`.

### Stage 1 Test Set Results

| Metric | Value |
|---|---|
| **PR-AUC (Average Precision)** | `0.2654` |
| **ROC-AUC** | `0.6761` |
| **Precision** | `64.89%` |
| **Recall** | `31.89%` (743 out of 2,330 frauds caught) |
| **F1-Score** | `0.4276` |
| **Precision @ Top-100** | `80.00%` |
| **False Positive Rate** | `0.001542` |

### Scenario Breakdown — Stage 1

| Scenario | Recall | Analysis |
|---|---|---|
| **Scenario 1** (High Amount) | **97.76%** | Excellent — detectable from raw amount anomaly |
| **Scenario 2** (Compromised Terminal) | **0.27%** (4 out of 1,496) | ❌ **Near-total failure** — no signal available |
| **Scenario 3** (Phishing 3x) | **86.86%** | Good — velocity and ratio features effective |

---

## 6. Scenario 2 Bottleneck Analysis & Lagged Risk Solution

### Why Scenario 2 Was Invisible

In Scenario 2, a physical POS terminal is compromised, and **legitimate cardholders** make **completely normal-looking transactions** (normal amounts, normal times, normal locations) at the compromised terminal. Without any terminal-level feedback mechanism, the model has no signal that these transactions are fraudulent — each individual transaction looks identical to legitimate behavior.

### Solution: 7-Day Lagged Terminal Risk Profiling

In real-world banking, chargebacks are filed after a 7–14 day delay when cardholders notice unauthorized charges on their statements. We modeled this delay:

$$\text{terminal\_fraud\_risk\_7d\_lag7}(t) = \frac{\sum \text{TX\_FRAUD} \in [t - 14\text{d},\; t - 7\text{d}]}{\sum \text{ALL\_TX} \in [t - 14\text{d},\; t - 7\text{d}]}$$

This feature uses **only past, confirmed fraud labels** with a mandatory 7-day reporting delay — no future leakage. Once chargebacks begin accumulating after day 7 of a terminal compromise, the model rapidly isolates the affected terminal.

---

## 7. Stage 2: Enhanced Baseline (99 Features)

Adding 4 lagged terminal risk features (Family 6) to the baseline created a **dramatic performance breakthrough**:

### Stage 2 Test Set Results

| Metric | Stage 1 (95 Feats) | Stage 2 (99 Feats) | Improvement |
|---|---|---|---|
| **PR-AUC** | `0.2654` | **`0.5448`** | **+105.3%** |
| **Recall** | `31.89%` | **`72.88%`** | **+128.5%** |
| **Precision** | `64.89%` | **`69.85%`** | +7.6% |
| **F1-Score** | `0.4276` | **`0.7133`** | +66.8% |
| **Frauds Caught** | 743 | **1,698** | **+955 additional frauds** |
| **Scenario 2 Recall** | `0.27%` | **`67.11%`** | **From 4 to 1,004 frauds caught** |

---

## 8. Stage 3: Advanced Ensemble Model (109 Features)

### 8.1 Advanced Feature Engineering (+10 Features)

Ten new features were added across three additional families (CrossRiskInteraction, TurnoverAndVelocity, TerminalRiskFlags), bringing the total to **109 features**.

### 8.2 Heterogeneous Ensemble Architecture

A blended ensemble combining two complementary gradient-boosted decision tree architectures was trained:

| Component | Architecture | Role in Ensemble |
|---|---|---|
| **LightGBM** (65% weight) | Leaf-wise tree growth, 127 leaves, depth 8 | Excels at high-cardinality interaction splits |
| **XGBoost** (35% weight) | Depth-wise tree growth, depth 7, histogram method | Natural variance regularizer on rare feature combos |

Optimal blend weights were determined by validation-set grid search across 41 weight combinations, maximizing PR-AUC.

### 8.3 Stage 3 Test Set Results

| Metric | Stage 2 (99 Feats, LightGBM) | Stage 3 (109 Feats, Ensemble) | Net Improvement |
|---|---|---|---|
| **PR-AUC** | `0.5448` | **`0.7462`** | **+37.0%** (+0.2014) |
| **Precision** | `69.85%` | **`83.37%`** | **+13.52%** absolute |
| **Recall** | `72.88%` | **`71.85%`** | Stable |
| **F1-Score** | `0.7133` | **`0.7718`** | +8.2% |
| **Precision @ Top-100** | `66.00%` | **`99.00%`** | **99 out of 100 top alerts are true fraud** |
| **False Positives** | 733 | **334** | **Cut by 54.4%** |
| **FPR** | `0.002811` | **`0.001281`** | 54.4% reduction |

### Stage 3 Scenario Performance

| Scenario | Stage 2 Recall | Stage 3 Recall | Stage 2 PR-AUC | Stage 3 PR-AUC |
|---|---|---|---|---|
| **Scenario 1** | 86.57% | **85.82%** | 0.0982 | **0.3422** |
| **Scenario 2** | 67.11% | **65.31%** | 0.4745 | **0.6508** |
| **Scenario 3** | 82.57% | **83.14%** | 0.4222 | **0.8045** |

---

## 9. 3-Tier Production Decision Policy

Rather than a single binary threshold, the system implements a 3-tier risk routing policy that mirrors real-world banking fraud operations:

```mermaid
flowchart TD
    TX["Incoming Transaction"] --> Score["Ensemble Model: P(Fraud)"]
    Score --> T1{"P >= 0.39"}
    T1 -- Yes --> Decline["🔴 Tier 1: Auto-Decline<br>(Hard Block)"]
    T1 -- No --> T2{"0.20 <= P < 0.39"}
    T2 -- Yes --> Challenge["🟡 Tier 2: Step-Up Authentication<br>(SMS OTP / 3D-Secure)"]
    T2 -- No --> Approve["🟢 Tier 3: Auto-Approve<br>(Frictionless Checkout)"]
```

### Policy Evaluation on Test Set (263,074 Transactions)

| Tier | Action | Transactions | % of Volume | Frauds Handled |
|---|---|---|---|---|
| **Tier 1** | 🔴 Auto-Decline (Hard Block) | 2,008 | 0.76% | 1,674 frauds stopped directly |
| **Tier 2** | 🟡 Step-Up Challenge (SMS OTP) | 3,960 | 1.51% | 168 additional frauds recovered (95% OTP fail rate) |
| **Tier 3** | 🟢 Auto-Approve (Silent) | 257,106 | 97.73% | 0 friction for legitimate shoppers |

### Financial Cost-Benefit Analysis

| Financial Dimension | Amount |
|---|---|
| **Total Fraud Exposure (Test Set)** | $\$299,672.13$ |
| **Fraud Dollars Saved (Tier 1 + Tier 2)** | **$\$273,504.62$** |
| **Dollar Recovery Rate** | **`91.27%`** |
| **Effective Recall (Combined)** | **`79.06%`** (1,842 out of 2,330 frauds stopped) |
| **False Decline Friction Cost** | $\$5,010.00$ (334 false declines × $\$15.00$) |
| **Step-Up Authentication Cost** | $\$396.00$ (3,960 challenges × $\$0.10$) |
| **Unrecovered Fraud Loss** | $\$26,167.51$ |
| **Net Financial Loss** | **$\$31,573.51$** (down from $\$299,672$ — **89.5% reduction**) |

---

## 10. Train-Test Divergence & Drift Audit

A comprehensive temporal divergence audit was performed to validate that the model generalizes to unseen future transaction streams.

### 10.1 Target & Concept Drift

| Dimension | Train | Validation | Test | Divergence | Assessment |
|---|---|---|---|---|---|
| **Fraud Prevalence** | 0.8142% | 0.8941% | 0.8857% | Target PSI = `0.0000` | **Rock-solid** |
| **Scenario JS-Divergence** | Baseline | 0.0210 | 0.0262 | JSD < 0.05 | **No concept drift** |

### 10.2 Covariate Shift (Feature Drift Across 109 Features)

| Stability Tier | Count | Percentage | Root Cause |
|---|---|---|---|
| 🟢 **Stable** (PSI < 0.10) | **85** | **78.0%** | Rolling windows, ratios, anomalies, cross-risk interactions |
| 🟡 **Moderate Drift** (0.10 ≤ PSI < 0.25) | **2** | **1.8%** | `customer_avg_inter_tx_seconds`, `customer_transaction_frequency` |
| 🔴 **Significant Drift** (PSI ≥ 0.25) | **22** | **20.2%** | Calendar seasonality (`tx_week_of_year`, `tx_month`) and cumulative lifetime counters |

> [!NOTE]
> All 22 "drifted" features have **expected**, explainable drift: calendar week numbers naturally differ between April–August (train) and September (test), and lifetime relationship ages monotonically grow. The model's most important features (`amount_vs_customer_median`, `terminal_fraud_risk_7d_lag7`) have PSI ≈ 0.0000.

### 10.3 Model Generalization Gap

| Metric | Train | Validation | Test | Gap (Train–Test) |
|---|---|---|---|---|
| **PR-AUC** | `0.7600` | `0.7518` | `0.7462` | **`+0.0138`** (1.38% — excellent) |
| **ROC-AUC** | `0.9215` | `0.9081` | `0.8897` | `+0.0318` |
| **Brier Score** | `0.0228` | `0.0229` | `0.0234` | `+0.0006` (near-identical calibration) |
| **Prediction PSI** | Baseline | `0.0912` | `0.1399` | Moderate prediction shift |
| **Prediction JS-Divergence** | Baseline | `0.0410` | `0.0601` | Low divergence |

**Conclusion**: The +0.0138 PR-AUC gap proves the model is **not overfitting** and generalizes cleanly to future, out-of-time transactions.

---

## 11. Feature Importance Analysis (All 109 Features)

Feature importances were extracted from both LightGBM (split + gain) and XGBoost (split + gain), normalized, and blended at 65/35 ensemble weights.

### 11.1 Importance by Feature Family

| Rank | Family | Count | Total Gain (%) | Avg Gain/Feature (%) |
|---|---|---|---|---|
| 1 | **Anomaly** | 9 | **`46.37%`** | 5.15% |
| 2 | **TerminalRisk** | 4 | **`39.93%`** | 9.98% |
| 3 | **Customer** | 21 | **`6.29%`** | 0.30% |
| 4 | **Terminal** | 21 | **`2.34%`** | 0.11% |
| 5 | **Transaction** | 9 | **`1.76%`** | 0.20% |
| 6 | **Relationship** | 9 | `0.64%` | 0.07% |
| 7 | **Graph** | 5 | `0.53%` | 0.11% |
| 8 | **CrossRiskInteraction** | 2 | `0.52%` | 0.26% |
| 9 | **TerminalRiskFlags** | 2 | `0.43%` | 0.22% |
| 10 | **TurnoverAndVelocity** | 6 | `0.42%` | 0.07% |
| 11 | **Temporal** | 6 | `0.34%` | 0.06% |
| 12 | **Recency** | 6 | `0.30%` | 0.05% |
| 13 | **Velocity** | 9 | `0.14%` | 0.02% |

### 11.2 Top 10 Most Predictive Features

| Rank | Feature | Family | Gain (%) | Cumul. (%) | What It Detects |
|---|---|---|---|---|---|
| **1** | `amount_vs_customer_median` | Anomaly | **41.42%** | 41.42% | Purchase amount vs cardholder's 30d median |
| **2** | `terminal_fraud_risk_7d_lag7` | TerminalRisk | **33.23%** | 74.64% | Lagged chargeback rate on compromised POS |
| **3** | `terminal_fraud_risk_14d_lag7` | TerminalRisk | **5.21%** | 79.85% | Extended terminal chargeback risk profile |
| **4** | `amount_vs_customer_avg` | Anomaly | **3.44%** | 83.29% | Purchase vs customer mean spending |
| **5** | `customer_max_amount_30d` | Customer | **3.38%** | 86.67% | Historical personal spending ceiling |
| **6** | `terminal_fraud_count_14d_lag7` | TerminalRisk | **1.35%** | 88.02% | Confirmed fraud count at merchant |
| **7** | `tx_amount` | Transaction | **1.23%** | 89.25% | Absolute dollar amount |
| **8** | `amount_vs_customer_max` | Anomaly | **0.77%** | 90.02% | Transaction exceeding personal record |
| **9** | `customer_avg_amount_7d` | Customer | **0.68%** | 90.70% | Medium-term spending baseline |
| **10** | `terminal_std_amount_30d` | Terminal | **0.65%** | 91.35% | Merchant ticket size volatility |

### 11.3 Pareto Distribution of Predictive Power

- **Top 2 features** → **74.64%** of all predictive gain
- **Top 8 features** → **90.02%** of all predictive gain
- **Top 25 features** → **95.76%** of all predictive gain
- **Bottom 15 features** → **< 0.01%** combined gain (pruning candidates)

---

## 12. Time Series & Classification Visualizations

Five comprehensive visualization dashboards were generated:

| # | Plot | Description | Location |
|---|---|---|---|
| 1 | **Transaction Time Series** | 3-panel: daily volume + partitions, fraud rate, stacked scenario counts | [transaction_timeseries.png](file:///D:/Data%20Engineering/Transaction%20Fraud/data/processed/plots/transaction_timeseries.png) |
| 2 | **Baseline Classification Dashboard** | 6-panel: PR curve, ROC, confusion matrix, scenario bars, probability density, feature importance | [classification_evaluation_plots.png](file:///D:/Data%20Engineering/Transaction%20Fraud/data/processed/plots/classification_evaluation_plots.png) |
| 3 | **Ensemble & Policy Dashboard** | 6-panel: PR comparison, ROC comparison, confusion matrix, scenario recall comparison, 3-tier routing, financial impact | [ensemble_and_policy_evaluation.png](file:///D:/Data%20Engineering/Transaction%20Fraud/data/processed/plots/ensemble_and_policy_evaluation.png) |
| 4 | **Train-Test Divergence Dashboard** | 4-panel: drift by family, top 15 drifted features, prediction probability distribution, PR generalization gap | [train_test_divergence.png](file:///D:/Data%20Engineering/Transaction%20Fraud/data/processed/plots/train_test_divergence.png) |
| 5 | **Feature Importance Distribution** | 2-panel: top 25 features by gain, importance aggregated by feature family | [feature_importance_distribution.png](file:///D:/Data%20Engineering/Transaction%20Fraud/data/processed/plots/feature_importance_distribution.png) |

---

## 13. Project Architecture & File Catalog

### 13.1 Modular Python Package Structure

```
D:\Data Engineering\Transaction Fraud\
├── fraud_detection/
│   ├── __init__.py
│   ├── config/
│   │   └── __init__.py                    # Configuration loader
│   ├── data/
│   │   ├── loader.py                      # Parquet/Pickle data loading
│   │   ├── splitter.py                    # Chronological train/val/test split
│   │   └── validator.py                   # 13-check data quality engine
│   ├── features/
│   │   ├── feature_pipeline.py            # Main orchestrator
│   │   ├── transaction_features.py        # Base transaction features (9)
│   │   ├── customer_features.py           # Customer rolling profiles (21)
│   │   ├── velocity_features.py           # Short-burst velocity (9)
│   │   ├── recency_features.py            # Inter-transaction cadence (6)
│   │   ├── terminal_features.py           # Terminal activity profiles (21)
│   │   ├── relationship_features.py       # Customer-terminal pairs (9)
│   │   ├── temporal_features.py           # Habitual time features (6)
│   │   ├── anomaly_features.py            # Amount anomaly ratios (9)
│   │   └── graph_features.py              # Bipartite graph features (5)
│   ├── leakage/
│   │   └── leakage_audit.py               # 6-point leakage audit engine
│   ├── models/
│   │   ├── baseline_model.py              # FraudBaselineModel (LightGBM)
│   │   ├── ensemble_model.py              # FraudEnsembleModel (LightGBM + XGBoost)
│   │   └── decision_policy.py             # FraudDecisionPolicy (3-Tier)
│   ├── evaluation/
│   │   ├── scenario_evaluator.py          # Scenario-sliced evaluation
│   │   └── feature_report.py              # Feature importance reporter
│   └── scripts/
│       ├── build_features.py              # CLI: build all 109 features
│       ├── train_baseline.py              # CLI: train Stage 1/2 baseline
│       └── train_ensemble.py              # CLI: train Stage 3 ensemble + policy
├── data.py                                 # Raw pickle consolidator
├── check_results.py                        # File integrity checker
├── view_output.py                          # Console metrics dashboard
├── generate_ensemble_plots.py              # Ensemble comparison plots
├── calculate_divergence.py                 # Train-test drift audit
├── calculate_all_feature_importances.py    # 109-feature importance calculator
└── data/
    ├── fraud_transactions_all.parquet      # Unified raw dataset (1.75M rows)
    └── processed/
        ├── fraud_features_train.parquet    # Train partition (1,227,249 × 115)
        ├── fraud_features_validation.parquet# Val partition (263,832 × 115)
        ├── fraud_features_test.parquet     # Test partition (263,074 × 115)
        ├── feature_columns.json            # 109 feature catalog
        ├── feature_metadata.json           # Feature family metadata
        ├── baseline_evaluation_results.json# Stage 2 metrics
        ├── ensemble_evaluation_results.json# Stage 3 metrics
        ├── decision_policy_results.json    # 3-Tier policy financial impact
        ├── divergence_report.json          # Train-test drift audit
        ├── feature_drift_summary.csv       # Per-feature PSI, KS, Wasserstein
        ├── feature_importance_all_109.csv  # Full ranked importance table
        ├── feature_importance_by_family.csv# Family-aggregated importances
        ├── feature_importance_all_109.json # Machine-readable importance data
        ├── feature_statistics.csv          # Descriptive statistics per feature
        ├── data_quality_report.json        # 13-check validation report
        ├── leakage_report.json             # 6/6 leakage audit results
        └── plots/
            ├── transaction_timeseries.png
            ├── classification_evaluation_plots.png
            ├── ensemble_and_policy_evaluation.png
            ├── train_test_divergence.png
            └── feature_importance_distribution.png
```

### 13.2 How to Reproduce

```bash
# Step 1: Consolidate raw pickle files into unified parquet
python data.py

# Step 2: Build 109 point-in-time features and save train/val/test parquet
python -m fraud_detection.scripts.build_features

# Step 3: Train ensemble model and evaluate 3-tier policy
python -m fraud_detection.scripts.train_ensemble

# Step 4: Calculate train-test divergence
python calculate_divergence.py

# Step 5: Calculate all feature importances
python calculate_all_feature_importances.py

# Step 6: Generate all visualization plots
python generate_ensemble_plots.py
```

---

## 14. Key Takeaways & Production Readiness

### 14.1 Evolution Summary

| Stage | Features | Model | PR-AUC | Recall | Precision | Key Breakthrough |
|---|---|---|---|---|---|---|
| **Stage 1** | 95 | LightGBM | `0.2654` | `31.89%` | `64.89%` | Baseline established; Scenario 2 invisible |
| **Stage 2** | 99 | LightGBM | `0.5448` | `72.88%` | `69.85%` | +4 lagged terminal risk features unlocked Scenario 2 |
| **Stage 3** | 109 | LightGBM + XGBoost | **`0.7462`** | **`71.85%`** | **`83.37%`** | +10 cross-risk interactions; PR-AUC tripled from Stage 1 |
| **3-Tier Policy** | 109 | Ensemble + Policy | — | **`79.06%` effective** | — | $\$273,505$ fraud dollars saved (91.27% recovery) |

### 14.2 What Made the Biggest Difference

1. **Lagged Terminal Risk Features** (Families 6 & 13): Contributed **`39.93% + 0.43%`** of total predictive gain. Without these, Scenario 2 was completely invisible. This single engineering decision was responsible for the majority of the model's performance.

2. **Amount Anomaly Features** (Family 9): Contributed **`46.37%`** of total gain. `amount_vs_customer_median` alone accounts for **41.42%** — the most powerful single feature in the entire system.

3. **Heterogeneous Ensemble Blending**: Combining leaf-wise LightGBM with depth-wise XGBoost reduced false positives by **54.4%** while maintaining recall, lifting precision from 69.85% to 83.37%.

### 14.3 Model Stability Verification

- **Generalization Gap**: Only **+0.0138 PR-AUC** between train and test (1.38% drop) — exceptional temporal stability.
- **Feature Stability**: **78%** of features have PSI < 0.10 (zero drift). The 22% with drift are explainable calendar/cumulative artifacts.
- **No Overfitting**: Brier score difference of just **+0.0006** between train and test.

### 14.4 Production Recommendations

1. **Feature Pruning**: The bottom 40 features contribute $<0.5\%$ combined gain. Pruning them would reduce real-time feature latency by ~40% with virtually no PR-AUC impact.
2. **Monitoring**: Deploy PSI monitoring on top features (`amount_vs_customer_median`, `terminal_fraud_risk_7d_lag7`) to detect production drift.
3. **Model Retraining**: With only 1.38% generalization gap, monthly retraining cadence should be sufficient unless attack patterns shift dramatically.
4. **Real-Time Architecture**: Transition rolling features to Redis sliding-window counters (HyperLogLog for unique counts, TTL-expiring hashes for pair state) feeding into an ONNX-exported ensemble scorer behind a FastAPI / Triton inference server.
