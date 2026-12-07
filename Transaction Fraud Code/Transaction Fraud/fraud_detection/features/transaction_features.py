"""Base transaction features module (Step 3)."""

import polars as pl


def extract_transaction_features(df: pl.DataFrame) -> pl.DataFrame:
    """Extract base transaction features from raw transaction fields.

    Features created:
    - tx_amount: Raw transaction amount
    - tx_amount_log: Log-transformed amount log1p(tx_amount)
    - tx_hour: Hour of the transaction (0-23)
    - tx_minute: Minute of the transaction (0-59)
    - tx_day_of_week: Day of week (0=Mon, 6=Sun)
    - tx_day_of_month: Day of month (1-31)
    - tx_week_of_year: ISO calendar week of year (1-53)
    - tx_month: Month of transaction (1-12)
    - tx_is_weekend: Binary indicator if transaction falls on Saturday/Sunday

    Note: TRANSACTION_ID, CUSTOMER_ID, and TERMINAL_ID are never included as numerical predictors.
    """
    return df.select([
        pl.col("TX_AMOUNT").alias("tx_amount"),
        pl.col("TX_AMOUNT").log1p().alias("tx_amount_log"),
        pl.col("TX_DATETIME").dt.hour().cast(pl.Int32).alias("tx_hour"),
        pl.col("TX_DATETIME").dt.minute().cast(pl.Int32).alias("tx_minute"),
        pl.col("TX_DATETIME").dt.weekday().sub(1).cast(pl.Int32).alias("tx_day_of_week"),
        pl.col("TX_DATETIME").dt.day().cast(pl.Int32).alias("tx_day_of_month"),
        pl.col("TX_DATETIME").dt.week().cast(pl.Int32).alias("tx_week_of_year"),
        pl.col("TX_DATETIME").dt.month().cast(pl.Int32).alias("tx_month"),
        (pl.col("TX_DATETIME").dt.weekday() >= 6).cast(pl.Int32).alias("tx_is_weekend"),
    ])
