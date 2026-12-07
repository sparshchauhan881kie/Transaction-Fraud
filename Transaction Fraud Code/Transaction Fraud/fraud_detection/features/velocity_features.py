"""Customer velocity features module (Step 6)."""

import polars as pl


def extract_velocity_features(df_sorted: pl.DataFrame, cust_features: pl.DataFrame | None = None) -> pl.DataFrame:
    """Extract fine-grained customer velocity burst features and velocity ratios.

    Windows: 1m, 5m, 15m, 30m.
    Ratios: customer_velocity_ratio, customer_amount_velocity_ratio.

    Args:
        df_sorted: DataFrame sorted by ['TX_DATETIME', 'TRANSACTION_ID'] containing '__orig_idx__'.
        cust_features: Optional precomputed customer features containing 1h and 24h metrics for ratios.

    Returns:
        DataFrame containing velocity features, aligned to df_sorted.
    """
    df_cust = df_sorted.sort(["CUSTOMER_ID", "TX_DATETIME", "TRANSACTION_ID"])

    c_1m = df_cust.rolling(
        index_column="TX_DATETIME", period="1m", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_1min"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    c_5m = df_cust.rolling(
        index_column="TX_DATETIME", period="5m", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_5min"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("customer_amount_sum_5min"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    c_15m = df_cust.rolling(
        index_column="TX_DATETIME", period="15m", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_15min"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("customer_amount_sum_15min"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    c_30m = df_cust.rolling(
        index_column="TX_DATETIME", period="30m", closed="left", group_by="CUSTOMER_ID"
    ).agg([
        pl.len().alias("customer_tx_count_30min"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("customer_amount_sum_30min"),
    ]).drop(["CUSTOMER_ID", "TX_DATETIME"])

    burst_df = pl.concat(
        [df_cust.select(["__orig_idx__"]), c_1m, c_5m, c_15m, c_30m],
        how="horizontal"
    ).sort("__orig_idx__").drop("__orig_idx__")

    # If cust_features provided, compute velocity ratios:
    # customer_velocity_ratio = count_1h / (count_24h / 24.0 + 1e-5)
    # customer_amount_velocity_ratio = sum_1h / (sum_24h / 24.0 + 1e-5)
    if cust_features is not None:
        c1h = cust_features["customer_tx_count_1h"]
        c24h = cust_features["customer_tx_count_24h"]
        s1h = cust_features["customer_amount_sum_1h"]
        s24h = cust_features["customer_amount_sum_24h"]

        vel_ratio = c1h / ((c24h / 24.0) + 1e-5)
        amt_vel_ratio = s1h / ((s24h / 24.0) + 1e-5)

        burst_df = burst_df.with_columns([
            vel_ratio.alias("customer_velocity_ratio"),
            amt_vel_ratio.alias("customer_amount_velocity_ratio"),
        ])

    return burst_df
