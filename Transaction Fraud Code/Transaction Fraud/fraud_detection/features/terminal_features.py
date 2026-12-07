"""Terminal historical features, customer diversity, and lagged fraud risk module (Steps 8, 9, 10)."""

import numpy as np
import polars as pl


def extract_terminal_features(df_sorted: pl.DataFrame) -> pl.DataFrame:
    """Extract point-in-time historical terminal behavioral and customer diversity features.

    All rolling windows use closed='left' so that the current transaction is strictly
    excluded from its own historical terminal statistics.

    Args:
        df_sorted: DataFrame sorted by ['TX_DATETIME', 'TRANSACTION_ID'] containing '__orig_idx__'.

    Returns:
        DataFrame containing terminal features, aligned to df_sorted.
    """
    df_term = df_sorted.sort(["TERMINAL_ID", "TX_DATETIME", "TRANSACTION_ID"])

    t_1h = df_term.rolling(
        index_column="TX_DATETIME", period="1h", closed="left", group_by="TERMINAL_ID"
    ).agg([
        pl.len().alias("terminal_tx_count_1h"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("terminal_amount_sum_1h"),
        pl.col("CUSTOMER_ID").n_unique().fill_null(0).alias("terminal_unique_customers_1h"),
    ]).drop(["TERMINAL_ID", "TX_DATETIME"])

    t_6h = df_term.rolling(
        index_column="TX_DATETIME", period="6h", closed="left", group_by="TERMINAL_ID"
    ).agg([
        pl.len().alias("terminal_tx_count_6h"),
    ]).drop(["TERMINAL_ID", "TX_DATETIME"])

    t_24h = df_term.rolling(
        index_column="TX_DATETIME", period="24h", closed="left", group_by="TERMINAL_ID"
    ).agg([
        pl.len().alias("terminal_tx_count_24h"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("terminal_amount_sum_24h"),
        pl.col("TX_AMOUNT").mean().fill_null(0.0).alias("terminal_avg_amount_1d"),
        pl.col("CUSTOMER_ID").n_unique().fill_null(0).alias("terminal_unique_customers_24h"),
    ]).drop(["TERMINAL_ID", "TX_DATETIME"])

    t_7d = df_term.rolling(
        index_column="TX_DATETIME", period="7d", closed="left", group_by="TERMINAL_ID"
    ).agg([
        pl.len().alias("terminal_tx_count_7d"),
        pl.col("TX_AMOUNT").sum().fill_null(0.0).alias("terminal_amount_sum_7d"),
        pl.col("TX_AMOUNT").mean().fill_null(0.0).alias("terminal_avg_amount_7d"),
        pl.col("CUSTOMER_ID").n_unique().fill_null(0).alias("terminal_unique_customers_7d"),
    ]).drop(["TERMINAL_ID", "TX_DATETIME"])

    t_30d = df_term.rolling(
        index_column="TX_DATETIME", period="30d", closed="left", group_by="TERMINAL_ID"
    ).agg([
        pl.len().alias("terminal_tx_count_30d"),
        pl.col("TX_AMOUNT").mean().fill_null(0.0).alias("terminal_avg_amount_30d"),
        pl.col("TX_AMOUNT").median().fill_null(0.0).alias("terminal_median_amount_30d"),
        pl.col("TX_AMOUNT").std().fill_null(0.0).alias("terminal_std_amount_30d"),
        pl.col("TX_AMOUNT").min().fill_null(0.0).alias("terminal_min_amount_30d"),
        pl.col("TX_AMOUNT").max().fill_null(0.0).alias("terminal_max_amount_30d"),
        pl.col("CUSTOMER_ID").n_unique().fill_null(0).alias("terminal_unique_customers_30d"),
    ]).drop(["TERMINAL_ID", "TX_DATETIME"])

    term_combined = pl.concat(
        [df_term.select(["__orig_idx__"]), t_1h, t_6h, t_24h, t_7d, t_30d],
        how="horizontal"
    ).sort("__orig_idx__").drop("__orig_idx__")

    # Terminal velocity ratios
    c1h = term_combined["terminal_tx_count_1h"]
    c24h = term_combined["terminal_tx_count_24h"]
    s1h = term_combined["terminal_amount_sum_1h"]
    s24h = term_combined["terminal_amount_sum_24h"]

    term_vel_ratio = c1h / ((c24h / 24.0) + 1e-5)
    term_amt_vel_ratio = s1h / ((s24h / 24.0) + 1e-5)

    term_combined = term_combined.with_columns([
        term_vel_ratio.alias("terminal_velocity_ratio"),
        term_amt_vel_ratio.alias("terminal_amount_velocity_ratio"),
    ])

    return term_combined


def extract_lagged_terminal_risk_features(
    df_sorted: pl.DataFrame,
    delay_days: int = 7,
) -> pl.DataFrame:
    """Extract point-in-time lagged terminal fraud risk profiles (solving compromised terminal Scenario 2).

    Uses a realistic chargeback confirmation delay (default: 7 days).
    Only confirmed frauds that occurred strictly BEFORE t - delay_days are included.
    Transactions occurring in [t - delay_days, t] and the current transaction are strictly excluded.

    Args:
        df_sorted: Chronologically sorted DataFrame containing TX_DATETIME, TERMINAL_ID, TX_FRAUD.
        delay_days: Minimum feedback delay in days (default: 7 days).

    Returns:
        DataFrame containing lagged terminal fraud risk features.
    """
    n_rows = len(df_sorted)
    t_min = df_sorted["TX_DATETIME"].min()
    times_all = ((df_sorted["TX_DATETIME"] - t_min).dt.total_seconds()).cast(pl.Int64).to_numpy()
    frauds_all = df_sorted["TX_FRAUD"].to_numpy()

    term_groups = df_sorted.select("TERMINAL_ID").to_pandas().groupby("TERMINAL_ID").indices

    delay_sec = delay_days * 86400
    w_7d = 7 * 86400
    w_14d = 14 * 86400
    w_28d = 28 * 86400

    risk_7d = np.zeros(n_rows, dtype=np.float32)
    risk_14d = np.zeros(n_rows, dtype=np.float32)
    risk_28d = np.zeros(n_rows, dtype=np.float32)
    cnt_14d = np.zeros(n_rows, dtype=np.float32)

    for term_id, idxs in term_groups.items():
        times = times_all[idxs]
        frauds = frauds_all[idxs]
        n = len(times)

        prefix_f = np.zeros(n + 1, dtype=np.int32)
        prefix_f[1:] = np.cumsum(frauds)

        delayed_t = times - delay_sec
        u_idx = np.searchsorted(times, delayed_t, side="right")

        # 7d window
        l_7d = np.searchsorted(times, delayed_t - w_7d, side="left")
        c_7d = u_idx - l_7d
        f_7d = prefix_f[u_idx] - prefix_f[l_7d]
        risk_7d[idxs] = np.where(c_7d > 0, f_7d / (c_7d + 1e-5), 0.0)

        # 14d window
        l_14d = np.searchsorted(times, delayed_t - w_14d, side="left")
        c_14d = u_idx - l_14d
        f_14d = prefix_f[u_idx] - prefix_f[l_14d]
        risk_14d[idxs] = np.where(c_14d > 0, f_14d / (c_14d + 1e-5), 0.0)
        cnt_14d[idxs] = f_14d

        # 28d window
        l_28d = np.searchsorted(times, delayed_t - w_28d, side="left")
        c_28d = u_idx - l_28d
        f_28d = prefix_f[u_idx] - prefix_f[l_28d]
        risk_28d[idxs] = np.where(c_28d > 0, f_28d / (c_28d + 1e-5), 0.0)

    return pl.DataFrame({
        "terminal_fraud_risk_7d_lag7": risk_7d,
        "terminal_fraud_risk_14d_lag7": risk_14d,
        "terminal_fraud_risk_28d_lag7": risk_28d,
        "terminal_fraud_count_14d_lag7": cnt_14d,
    })
