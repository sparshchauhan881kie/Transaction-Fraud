"""Customer recency and inter-transaction interval features module (Step 7)."""

import polars as pl


def extract_recency_features(df_sorted: pl.DataFrame) -> pl.DataFrame:
    """Extract point-in-time customer recency and inter-transaction statistics.

    Features created:
    - time_since_customer_tx_seconds: Elapsed time since customer's previous transaction
    - time_since_customer_tx_minutes: Elapsed time in minutes
    - time_since_customer_tx_hours: Elapsed time in hours
    - customer_avg_inter_tx_seconds: Running average of prior inter-transaction intervals
    - customer_std_inter_tx_seconds: Running standard deviation of prior intervals
    - customer_transaction_frequency: Estimated transaction rate (transactions per day)

    Args:
        df_sorted: DataFrame sorted chronologically by ['TX_DATETIME', 'TRANSACTION_ID'].

    Returns:
        DataFrame containing customer recency features.
    """
    dt_sec = pl.col("TX_TIME_SECONDS").diff().over("CUSTOMER_ID")
    prior_intervals = dt_sec.shift(1).over("CUSTOMER_ID")
    valid_count = prior_intervals.is_not_null().cum_sum().over("CUSTOMER_ID")
    cum_sum = prior_intervals.fill_null(0.0).cum_sum().over("CUSTOMER_ID")
    cum_sq = (prior_intervals.fill_null(0.0) ** 2).cum_sum().over("CUSTOMER_ID")

    avg_inter = pl.when(valid_count > 0).then(cum_sum / valid_count).otherwise(0.0)
    var_inter = pl.when(valid_count > 1).then(
        (cum_sq / valid_count) - (avg_inter ** 2)
    ).otherwise(0.0)
    std_inter = pl.when(var_inter > 0).then(var_inter.sqrt()).otherwise(0.0)

    time_sec_safe = dt_sec.fill_null(-1.0)
    freq_per_day = pl.when(avg_inter > 0).then(86400.0 / avg_inter).otherwise(0.0)

    return df_sorted.select([
        time_sec_safe.alias("time_since_customer_tx_seconds"),
        (time_sec_safe / 60.0).alias("time_since_customer_tx_minutes"),
        (time_sec_safe / 3600.0).alias("time_since_customer_tx_hours"),
        avg_inter.alias("customer_avg_inter_tx_seconds"),
        std_inter.alias("customer_std_inter_tx_seconds"),
        freq_per_day.alias("customer_transaction_frequency"),
    ])
