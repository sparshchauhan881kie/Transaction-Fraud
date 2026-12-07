"""Customer and Terminal amount anomaly features module (Steps 5 & 10)."""

import numpy as np
import polars as pl


def extract_anomaly_features(
    df_sorted: pl.DataFrame,
    cust_features: pl.DataFrame,
    term_features: pl.DataFrame,
    epsilon: float = 1e-5,
) -> pl.DataFrame:
    """Extract point-in-time amount anomaly features against customer and terminal baselines.

    Features created:
    - amount_vs_customer_avg: Ratio of tx_amount to customer's 30d average
    - amount_vs_customer_median: Ratio of tx_amount to customer's 30d median
    - amount_vs_customer_max: Ratio of tx_amount to customer's 30d max
    - amount_zscore_customer: Z-score of tx_amount relative to customer's 30d mean and std
    - amount_percentile_customer: Min-max normalized position within customer's 30d range
    - amount_vs_terminal_avg: Ratio of tx_amount to terminal's 30d average
    - amount_vs_terminal_median: Ratio of tx_amount to terminal's 30d median
    - amount_zscore_terminal: Z-score of tx_amount relative to terminal's 30d mean and std
    - amount_percentile_terminal: Min-max normalized position within terminal's 30d range

    Safe defaults applied for cold-start (no history):
    - Ratios default to 1.0
    - Z-scores default to 0.0
    - Percentiles default to 0.5
    """
    amt = df_sorted["TX_AMOUNT"].to_numpy().astype(np.float64)

    # Customer baselines
    c_count = cust_features["customer_tx_count_30d"].to_numpy()
    c_avg = cust_features["customer_avg_amount_30d"].to_numpy().astype(np.float64)
    c_med = cust_features["customer_median_amount_30d"].to_numpy().astype(np.float64)
    c_max = cust_features["customer_max_amount_30d"].to_numpy().astype(np.float64)
    c_min = cust_features["customer_min_amount_30d"].to_numpy().astype(np.float64)
    c_std = cust_features["customer_std_amount_30d"].to_numpy().astype(np.float64)

    c_has_hist = c_count > 0

    amt_vs_c_avg = np.where(c_has_hist & (c_avg > 0), amt / (c_avg + epsilon), 1.0)
    amt_vs_c_med = np.where(c_has_hist & (c_med > 0), amt / (c_med + epsilon), 1.0)
    amt_vs_c_max = np.where(c_has_hist & (c_max > 0), amt / (c_max + epsilon), 1.0)
    amt_z_c = np.where(c_has_hist & (c_std > 0), (amt - c_avg) / (c_std + epsilon), 0.0)
    amt_pct_c = np.where(
        c_has_hist & (c_max > c_min),
        (amt - c_min) / (c_max - c_min + epsilon),
        0.5,
    )

    # Terminal baselines
    t_count = term_features["terminal_tx_count_30d"].to_numpy()
    t_avg = term_features["terminal_avg_amount_30d"].to_numpy().astype(np.float64)
    t_med = term_features["terminal_median_amount_30d"].to_numpy().astype(np.float64)
    t_max = term_features["terminal_max_amount_30d"].to_numpy().astype(np.float64)
    t_min = term_features["terminal_min_amount_30d"].to_numpy().astype(np.float64)
    t_std = term_features["terminal_std_amount_30d"].to_numpy().astype(np.float64)

    t_has_hist = t_count > 0

    amt_vs_t_avg = np.where(t_has_hist & (t_avg > 0), amt / (t_avg + epsilon), 1.0)
    amt_vs_t_med = np.where(t_has_hist & (t_med > 0), amt / (t_med + epsilon), 1.0)
    amt_z_t = np.where(t_has_hist & (t_std > 0), (amt - t_avg) / (t_std + epsilon), 0.0)
    amt_pct_t = np.where(
        t_has_hist & (t_max > t_min),
        (amt - t_min) / (t_max - t_min + epsilon),
        0.5,
    )

    return pl.DataFrame({
        "amount_vs_customer_avg": amt_vs_c_avg,
        "amount_vs_customer_median": amt_vs_c_med,
        "amount_vs_customer_max": amt_vs_c_max,
        "amount_zscore_customer": amt_z_c,
        "amount_percentile_customer": amt_pct_c,
        "amount_vs_terminal_avg": amt_vs_t_avg,
        "amount_vs_terminal_median": amt_vs_t_med,
        "amount_zscore_terminal": amt_z_t,
        "amount_percentile_terminal": amt_pct_t,
    })
