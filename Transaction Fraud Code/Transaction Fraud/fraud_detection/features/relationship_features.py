"""Customer × Terminal relationship features module (Steps 11 & 12)."""

import polars as pl


def extract_relationship_features(df_sorted: pl.DataFrame) -> pl.DataFrame:
    """Extract point-in-time features modeling the Customer x Terminal relationship.

    Features created:
    - customer_terminal_tx_count: Count of prior transactions between this customer and terminal
    - is_new_customer_terminal: Binary indicator if this is the first interaction between customer and terminal
    - customer_terminal_amount_sum: Historical sum of amounts between this customer and terminal
    - customer_terminal_avg_amount: Historical average amount between this customer and terminal
    - customer_terminal_max_amount: Historical max amount between this customer and terminal
    - customer_terminal_first_seen: Timestamp (in days from start) of the first transaction together (-1.0 if new)
    - customer_terminal_last_seen: Elapsed seconds since the previous transaction between this pair (-1.0 if new)
    - customer_terminal_relationship_age_days: Elapsed days since the first transaction between this pair (0.0 if new)
    - customer_primary_terminal_ratio: Fraction of customer's prior transaction history spent at their primary terminal

    Args:
        df_sorted: DataFrame sorted chronologically by ['TX_DATETIME', 'TRANSACTION_ID'].

    Returns:
        DataFrame containing relationship features, aligned to df_sorted.
    """
    pair_count = pl.int_range(0, pl.len()).over(["CUSTOMER_ID", "TERMINAL_ID"])
    is_new = (pair_count == 0).cast(pl.Int32)
    pair_sum = pl.col("TX_AMOUNT").shift(1).cum_sum().over(["CUSTOMER_ID", "TERMINAL_ID"]).fill_null(0.0)
    pair_avg = pl.when(pair_count > 0).then(pair_sum / pair_count).otherwise(0.0)
    pair_max = pl.col("TX_AMOUNT").shift(1).cum_max().over(["CUSTOMER_ID", "TERMINAL_ID"]).fill_null(0.0)

    first_sec = pl.col("TX_TIME_SECONDS").first().over(["CUSTOMER_ID", "TERMINAL_ID"])
    first_seen_days = pl.when(pair_count > 0).then(first_sec / 86400.0).otherwise(-1.0)
    rel_age_days = pl.when(pair_count > 0).then((pl.col("TX_TIME_SECONDS") - first_sec) / 86400.0).otherwise(0.0)
    last_seen_sec = pl.col("TX_TIME_SECONDS").diff().over(["CUSTOMER_ID", "TERMINAL_ID"]).fill_null(-1.0)

    # Primary terminal ratio for customer
    cust_total_prior = pl.int_range(0, pl.len()).over("CUSTOMER_ID")
    max_prior_term_tx = pair_count.cum_max().over("CUSTOMER_ID")
    primary_ratio = pl.when(cust_total_prior > 0).then(max_prior_term_tx / cust_total_prior).otherwise(0.0)

    return df_sorted.select([
        pair_count.alias("customer_terminal_tx_count"),
        is_new.alias("is_new_customer_terminal"),
        pair_sum.alias("customer_terminal_amount_sum"),
        pair_avg.alias("customer_terminal_avg_amount"),
        pair_max.alias("customer_terminal_max_amount"),
        first_seen_days.alias("customer_terminal_first_seen"),
        last_seen_sec.alias("customer_terminal_last_seen"),
        rel_age_days.alias("customer_terminal_relationship_age_days"),
        primary_ratio.alias("customer_primary_terminal_ratio"),
    ])
