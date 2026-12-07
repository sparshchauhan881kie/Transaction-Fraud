"""Data validation module implementing 13-point data quality audit."""

from typing import Any
import logging
import polars as pl
import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "TRANSACTION_ID",
    "TX_DATETIME",
    "CUSTOMER_ID",
    "TERMINAL_ID",
    "TX_AMOUNT",
    "TX_TIME_SECONDS",
    "TX_TIME_DAYS",
    "TX_FRAUD",
    "TX_FRAUD_SCENARIO",
]


class DataValidationError(Exception):
    """Raised when data fails critical validation checks."""
    pass


def validate_raw_data(df: pl.DataFrame | pd.DataFrame) -> dict[str, Any]:
    """Execute complete 13-point data quality inspection on raw transactions.

    Args:
        df: Input DataFrame (Polars or Pandas).

    Returns:
        Structured dictionary containing the complete data quality report.

    Raises:
        DataValidationError: If any critical validation check fails.
    """
    is_polars = isinstance(df, pl.DataFrame)
    is_pandas = isinstance(df, pd.DataFrame)

    if not (is_polars or is_pandas):
        raise DataValidationError(
            f"Check 1 Failed: Expected Polars or Pandas DataFrame, got {type(df)}."
        )

    row_count = len(df)
    columns = list(df.columns)

    # 3. Column names check
    missing_cols = set(EXPECTED_COLUMNS) - set(columns)
    if missing_cols:
        raise DataValidationError(f"Check 3 Failed: Missing expected columns: {missing_cols}")

    # 4. Data types check & 8. TX_DATETIME parsing
    if is_polars:
        dtypes = {col: str(dtype) for col, dtype in zip(df.columns, df.dtypes)}
        is_datetime = df["TX_DATETIME"].dtype in (pl.Datetime, pl.Date)
        null_counts = {col: int(df[col].null_count()) for col in columns}
        duplicate_tx_ids = int(df["TRANSACTION_ID"].is_duplicated().sum())
        duplicate_rows = int(df.is_duplicated().sum())
        start_date = str(df["TX_DATETIME"].min())
        end_date = str(df["TX_DATETIME"].max())
        n_customers = int(df["CUSTOMER_ID"].n_unique())
        n_terminals = int(df["TERMINAL_ID"].n_unique())
        
        fraud_val_counts = df["TX_FRAUD"].value_counts().to_dicts()
        fraud_dist = {str(d["TX_FRAUD"]): int(d["count"]) for d in fraud_val_counts}
        total_fraud = fraud_dist.get("1", 0)
        fraud_rate = (total_fraud / row_count) * 100 if row_count > 0 else 0.0

        scenario_val_counts = df["TX_FRAUD_SCENARIO"].value_counts().sort("TX_FRAUD_SCENARIO").to_dicts()
        scenario_dist = {str(d["TX_FRAUD_SCENARIO"]): int(d["count"]) for d in scenario_val_counts}
    else:
        dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
        is_datetime = pd.api.types.is_datetime64_any_dtype(df["TX_DATETIME"])
        null_counts = {col: int(count) for col, count in df.isnull().sum().items()}
        duplicate_tx_ids = int(df["TRANSACTION_ID"].duplicated().sum())
        duplicate_rows = int(df.duplicated().sum())
        start_date = str(df["TX_DATETIME"].min())
        end_date = str(df["TX_DATETIME"].max())
        n_customers = int(df["CUSTOMER_ID"].nunique())
        n_terminals = int(df["TERMINAL_ID"].nunique())

        fraud_dist = {str(k): int(v) for k, v in df["TX_FRAUD"].value_counts().items()}
        total_fraud = fraud_dist.get("1", 0)
        fraud_rate = (total_fraud / row_count) * 100 if row_count > 0 else 0.0

        scenario_dist = {str(k): int(v) for k, v in df["TX_FRAUD_SCENARIO"].value_counts().sort_index().items()}

    # 5. Missing values check
    total_missing = sum(null_counts.values())

    # Compile report
    report: dict[str, Any] = {
        "check_1_dataframe_type": type(df).__name__,
        "check_2_row_count": row_count,
        "check_3_column_count": len(columns),
        "check_3_column_names": columns,
        "check_4_data_types": dtypes,
        "check_5_missing_values_total": total_missing,
        "check_5_missing_values_by_column": null_counts,
        "check_6_duplicate_transaction_ids": duplicate_tx_ids,
        "check_7_duplicate_rows": duplicate_rows,
        "check_8_datetime_parsed": bool(is_datetime),
        "check_9_date_range_start": start_date,
        "check_9_date_range_end": end_date,
        "check_10_unique_customers": n_customers,
        "check_11_unique_terminals": n_terminals,
        "check_12_fraud_distribution": fraud_dist,
        "check_12_fraud_rate_pct": round(fraud_rate, 4),
        "check_13_scenario_distribution": scenario_dist,
    }

    # Print complete Data Quality Report
    print("=" * 80)
    print("DATA QUALITY AUDIT REPORT")
    print("=" * 80)
    print(f"1. DataFrame Type       : {report['check_1_dataframe_type']}")
    print(f"2. Total Rows           : {row_count:,}")
    print(f"3. Total Columns        : {len(columns)} (All expected columns present)")
    print(f"4. Datetime Parsed      : {is_datetime}")
    print(f"5. Total Missing Values : {total_missing:,}")
    print(f"6. Duplicate TX IDs     : {duplicate_tx_ids:,}")
    print(f"7. Duplicate Rows       : {duplicate_rows:,}")
    print(f"8. Date Range           : {start_date} -> {end_date}")
    print(f"9. Unique Customers     : {n_customers:,}")
    print(f"10. Unique Terminals    : {n_terminals:,}")
    print(f"11. Fraud Distribution  : {fraud_dist} (Fraud Rate: {fraud_rate:.4f}%)")
    print(f"12. Fraud Scenarios     : {scenario_dist}")
    print("=" * 80)

    # Critical assertions
    if duplicate_tx_ids > 0:
        raise DataValidationError(f"Check 6 Failed: Found {duplicate_tx_ids} duplicate TRANSACTION_IDs!")
    if duplicate_rows > 0:
        raise DataValidationError(f"Check 7 Failed: Found {duplicate_rows} duplicate rows!")
    if not is_datetime:
        raise DataValidationError("Check 8 Failed: TX_DATETIME is not parsed as datetime!")
    if total_missing > 0:
        raise DataValidationError(f"Check 5 Failed: Found {total_missing} missing values in dataset!")

    logger.info("Data validation passed with 0 errors.")
    return report
