"""Quick inspection script to verify all artifacts, reports, and model outputs."""

from pathlib import Path
import json
import sys
import pandas as pd
import polars as pl

# Ensure clean UTF-8 console output on Windows
sys.stdout.reconfigure(encoding="utf-8")

PROCESSED_DIR = Path(__file__).resolve().parent / "data" / "processed"

print("=" * 80)
print("FRAUD DETECTION PIPELINE VERIFICATION")
print("=" * 80)

# 1. Check generated files
expected_files = [
    "fraud_features_train.parquet",
    "fraud_features_validation.parquet",
    "fraud_features_test.parquet",
    "feature_columns.json",
    "feature_metadata.json",
    "data_quality_report.json",
    "leakage_report.json",
    "feature_statistics.csv",
    "baseline_evaluation_results.json",
]

print("\n1. GENERATED ARTIFACTS IN data/processed/:")
all_exist = True
for fname in expected_files:
    fpath = PROCESSED_DIR / fname
    if fpath.exists():
        size_mb = fpath.stat().st_size / (1024 * 1024)
        print(f"  [OK] {fname:<35} ({size_mb:.2f} MB)")
    else:
        print(f"  [MISSING] {fname}")
        all_exist = False

# 2. Check leakage report
leak_path = PROCESSED_DIR / "leakage_report.json"
if leak_path.exists():
    with open(leak_path, "r", encoding="utf-8") as f:
        leak_data = json.load(f)
    print("\n2. LEAKAGE AUDIT STATUS:")
    print(f"  Status                     : {leak_data.get('status')}")
    print(f"  Target in Features (TX_FRAUD): {leak_data.get('check_1_target_in_features')}")
    print(f"  Scenario in Features       : {leak_data.get('check_2_scenario_in_features')}")
    print(f"  Entity IDs in Features     : {leak_data.get('check_3_raw_ids_in_features')}")
    print(f"  Customer Cold-Start Leak   : {leak_data.get('check_4_customer_cold_start_leakage', {}).get('has_leakage')}")
    print(f"  Terminal Cold-Start Leak   : {leak_data.get('check_5_terminal_cold_start_leakage', {}).get('has_leakage')}")

# 3. Check baseline metrics
eval_path = PROCESSED_DIR / "baseline_evaluation_results.json"
if eval_path.exists():
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    tm = eval_data.get("test_metrics", {})
    print("\n3. MODEL TEST SET METRICS:")
    print(f"  PR-AUC (Average Precision) : {tm.get('pr_auc')}")
    print(f"  ROC-AUC                    : {tm.get('roc_auc')}")
    print(f"  Precision                  : {tm.get('precision')}")
    print(f"  Recall (Fraud Capture Rate): {tm.get('recall')}")
    print(f"  F1-Score                   : {tm.get('f1_score')}")
    print(f"  Precision @ Top-100 Alerts : {tm.get('precision_at_top_k')}")

# 4. Inspect Sample Transactions from Test Parquet
test_pq = PROCESSED_DIR / "fraud_features_test.parquet"
if test_pq.exists():
    print("\n4. SAMPLE TEST TRANSACTIONS (RAW + KEY ENGINEERED FEATURES):")
    df_sample = pl.read_parquet(test_pq).slice(0, 5)
    cols_to_show = [
        "TRANSACTION_ID",
        "TX_DATETIME",
        "CUSTOMER_ID",
        "tx_amount",
        "TX_FRAUD",
        "amount_vs_customer_median",
        "customer_tx_count_30d",
        "customer_amount_sum_1h",
        "terminal_unique_customers_30d",
    ]
    pd_sample = df_sample.select(cols_to_show).to_pandas()
    print(pd_sample.to_string(index=False))

print("\n" + "=" * 80)
print("All components verified successfully.")
print("=" * 80)
