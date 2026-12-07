"""Temporal habitual behavior features module (Step 13)."""

import polars as pl


def extract_temporal_features(
    df_sorted: pl.DataFrame,
    min_tx_threshold: int = 10,
    prob_cutoff: float = 0.05,
) -> pl.DataFrame:
    """Extract point-in-time features capturing whether transaction occurs at an unusual hour/day for customer.

    Features created:
    - customer_transactions_at_current_hour: Number of historical transactions by this customer at this hour
    - customer_transactions_at_current_day_of_week: Number of historical transactions by this customer on this day of week
    - customer_hour_frequency: Fraction of customer's historical transactions at this hour
    - customer_day_frequency: Fraction of customer's historical transactions on this day of week
    - unusual_customer_hour: Flag (1/0) indicating an unusual transaction hour for this customer
    - unusual_customer_day: Flag (1/0) indicating an unusual transaction day for this customer

    Args:
        df_sorted: Chronologically sorted DataFrame.
        min_tx_threshold: Minimum customer historical transactions required before flagging unusual activity.
        prob_cutoff: Frequency cutoff below which activity is marked unusual.

    Returns:
        DataFrame containing temporal behavioral features.
    """
    tx_hour = pl.col("TX_DATETIME").dt.hour()
    tx_dow = pl.col("TX_DATETIME").dt.weekday().sub(1)

    c_prior = pl.int_range(0, pl.len()).over("CUSTOMER_ID")
    h_prior = pl.int_range(0, pl.len()).over(["CUSTOMER_ID", tx_hour])
    dow_prior = pl.int_range(0, pl.len()).over(["CUSTOMER_ID", tx_dow])

    h_freq = pl.when(c_prior > 0).then(h_prior / c_prior).otherwise(0.0)
    dow_freq = pl.when(c_prior > 0).then(dow_prior / c_prior).otherwise(0.0)

    unusual_h = (
        (c_prior >= min_tx_threshold) & (h_freq < prob_cutoff)
    ).cast(pl.Int32)

    unusual_dow = (
        (c_prior >= min_tx_threshold) & (dow_freq < prob_cutoff)
    ).cast(pl.Int32)

    return df_sorted.select([
        h_prior.alias("customer_transactions_at_current_hour"),
        dow_prior.alias("customer_transactions_at_current_day_of_week"),
        h_freq.alias("customer_hour_frequency"),
        dow_freq.alias("customer_day_frequency"),
        unusual_h.alias("unusual_customer_hour"),
        unusual_dow.alias("unusual_customer_day"),
    ])
