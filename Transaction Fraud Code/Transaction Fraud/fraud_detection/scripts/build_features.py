"""CLI entrypoint script to execute complete feature pipeline and save datasets (Steps 1-20)."""

from pathlib import Path
import json
import logging
import sys
import time
import polars as pl

from fraud_detection.config import load_config
from fraud_detection.data.loader import load_raw_data
from fraud_detection.data.validator import validate_raw_data
from fraud_detection.data.splitter import chronological_split
from fraud_detection.features.feature_pipeline import FeaturePipeline
from fraud_detection.leakage.leakage_audit import run_leakage_audit
from fraud_detection.evaluation.feature_report import generate_feature_quality_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_features")


def main() -> None:
    # Ensure stdout handles unicode properly on Windows
    sys.stdout.reconfigure(encoding="utf-8")

    start_total_time = time.time()
    logger.info("Starting Fraud Detection Feature Engineering Pipeline...")

    # Load configuration
    config = load_config()
    processed_dir = Path(config["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load and validate raw transactions
    raw_df = load_raw_data(
        file_path=config["data"].get("raw_parquet_path"),
        prefer_parquet=True,
        as_polars=True,
    )
    dq_report = validate_raw_data(raw_df)

    # Save Data Quality Report JSON
    dq_path = processed_dir / "data_quality_report.json"
    with open(dq_path, "w", encoding="utf-8") as f:
        json.dump(dq_report, f, indent=2)
    logger.info("Saved data quality report to %s", dq_path)

    # Step 2-14: Feature Pipeline extraction
    pipeline = FeaturePipeline(config=config)
    X_df, meta_df = pipeline.fit_transform(raw_df)

    # Combine X and metadata for chronological splitting
    full_processed_df = pl.concat([meta_df, X_df], how="horizontal")

    # Step 16: Chronological Data Split (70/15/15)
    train_ratio = config["split"]["train_ratio"]
    val_ratio = config["split"]["validation_ratio"]
    test_ratio = config["split"]["test_ratio"]

    train_df, val_df, test_df, split_meta = chronological_split(
        full_processed_df,
        train_ratio=train_ratio,
        validation_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    # Step 17: Automated Feature Leakage Audit
    train_meta = train_df.select(meta_df.columns)
    val_meta = val_df.select(meta_df.columns)
    test_meta = test_df.select(meta_df.columns)

    leakage_report = run_leakage_audit(
        X=X_df,
        meta=meta_df,
        train_meta=train_meta,
        val_meta=val_meta,
        test_meta=test_meta,
    )

    leakage_path = processed_dir / "leakage_report.json"
    with open(leakage_path, "w", encoding="utf-8") as f:
        json.dump(leakage_report, f, indent=2)
    logger.info("Saved leakage audit report to %s", leakage_path)

    # Step 18: Feature Quality Report & Target Correlation
    stats_csv_path = processed_dir / "feature_statistics.csv"
    generate_feature_quality_report(
        X=X_df,
        y=meta_df["TX_FRAUD"],
        output_csv_path=stats_csv_path,
    )

    # Step 19: Save Processed Datasets (Train, Val, Test Parquet)
    logger.info("Saving processed datasets to %s...", processed_dir)

    train_parquet_path = processed_dir / "fraud_features_train.parquet"
    val_parquet_path = processed_dir / "fraud_features_validation.parquet"
    test_parquet_path = processed_dir / "fraud_features_test.parquet"

    train_df.write_parquet(train_parquet_path, compression="zstd")
    val_df.write_parquet(val_parquet_path, compression="zstd")
    test_df.write_parquet(test_parquet_path, compression="zstd")

    logger.info("Saved Train dataset: %s (%s rows)", train_parquet_path, f"{len(train_df):,}")
    logger.info("Saved Validation dataset: %s (%s rows)", val_parquet_path, f"{len(val_df):,}")
    logger.info("Saved Test dataset: %s (%s rows)", test_parquet_path, f"{len(test_df):,}")

    # Save feature columns and metadata JSON
    feat_cols_path = processed_dir / "feature_columns.json"
    with open(feat_cols_path, "w", encoding="utf-8") as f:
        json.dump({
            "feature_columns": pipeline.all_feature_names,
            "feature_count": len(pipeline.all_feature_names),
            "feature_families": pipeline.feature_families,
            "meta_columns": list(meta_df.columns),
        }, f, indent=2)
    logger.info("Saved feature columns catalog to %s", feat_cols_path)

    feat_meta_path = processed_dir / "feature_metadata.json"
    with open(feat_meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_info": {
                "total_rows": len(full_processed_df),
                "total_features": len(pipeline.all_feature_names),
                "target_column": "TX_FRAUD",
                "scenario_column": "TX_FRAUD_SCENARIO",
            },
            "split_info": split_meta,
            "leakage_status": leakage_report["status"],
            "execution_duration_sec": round(time.time() - start_total_time, 2),
        }, f, indent=2)
    logger.info("Saved feature metadata to %s", feat_meta_path)

    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"Total Transactions Processed : {len(full_processed_df):,}")
    print(f"Total Predictive Features    : {len(pipeline.all_feature_names)}")
    print(f"Train Partition Rows         : {len(train_df):,}")
    print(f"Validation Partition Rows    : {len(val_df):,}")
    print(f"Test Partition Rows          : {len(test_df):,}")
    print(f"Data Leakage Audit           : {leakage_report['status']}")
    print(f"Total Elapsed Time           : {time.time() - start_total_time:.2f} seconds")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
