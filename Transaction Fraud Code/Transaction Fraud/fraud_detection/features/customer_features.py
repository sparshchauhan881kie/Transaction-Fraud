"""Customer behavioral rolling features module (Steps 4 & 12)."""

import polars as pl


def extract_customer_features(df_sorted: pl.DataFrame) -> pl.DataFrame:
    """Extract point-in-time historical customer behavioral and terminal diversity features.

    All rolling calculations use closed='left' so that the current transaction is strictly
    excluded from its own historical statistics (zero leakage).

    Args:
        df_sorted: DataFrame sorted by ['TX_DATETIME', 'TRANSACTION_ID'] containing an '__orig_idx__' column.

    Returns:
        DataFrame containing customer behavioral features, aligned to df_sorted.
    """
    df_cust = df_sorted.sort(["CUSTOMER_ID", "TX_DATETIME", "TRANSACTION_ID"])

    c_1h = df_cust.rolling(
        index_column="TX_DATETIME", period="1h", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_1h"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("customer_amount_sum_1h"),
        pl.col("TERMINAL_ID").n_unique().fill_null(0).alias("customer_unique_terminal_count_1h"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    c_6h = df_cust.rolling(
        index_column="TX_DATETIME", period="6h", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_6h"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("customer_amount_sum_6h"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    c_24h = df_cust.rolling(
        index_column="TX_DATETIME", period="24h", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_24h"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("customer_amount_sum_24h"),
        pl.col("TX_AMOUNT").mean().fill_null(0.0).alias("customer_avg_amount_1d"),
        pl.col("TERMINAL_ID").n_unique().fill_null(0).alias("customer_unique_terminal_count_24h"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    c_7d = df_cust.rolling(
        index_column="TX_DATETIME", period="7d", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_7d"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("customer_amount_sum_7d"),
        pl.col("TX_AMOUNT").mean().fill_null(0.0).alias("customer_avg_amount_7d"),
        pl.col("TERMINAL_ID").n_unique().fill_null(0).alias("customer_unique_terminal_count_7d"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    c_30d = df_cust.rolling(
        index_column="TX_DATETIME", period="30d", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_30d"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("customer_amount_sum_30d"),
        pl.col("TX_AMOUNT").mean().fill_null(0.0).alias("customer_avg_amount_30d"),
        pl.col("TX_AMOUNT").median().fill_null(0.0).alias("customer_median_amount_30d"),
        pl.col("TX_AMOUNT").std().fill_null(0.0).alias("customer_std_amount_30d"),
        pl.col("TX_AMOUNT").min().fill_null(0.0).alias("customer_min_amount_30d"),
        pl.col("TX_AMOUNT").max().fill_null(0.0).alias("customer_max_amount_30d"),
        pl.col("TERMINAL_ID").n_unique().fill_null(0).alias("customer_unique_terminal_count_30d"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    # Align back to original chronological ordering
    res = pl.concat(
        [df_cust.select(["__orig_idx__"]), c_1h, c_6h, c_24h, c_7d, c_30d],
        how="horizontal"
    ).sort("__orig_idx__").drop("__orig_idx__")

    return res
