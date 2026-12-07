"""Chronological data splitter module for point-in-time train/val/test partitions."""

from typing import Any
import logging
import polars as pl
import pandas as pd

logger = logging.getLogger(__name__)


def chronological_split(
    df: pl.DataFrame | pd.DataFrame,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[pl.DataFrame | pd.DataFrame, pl.DataFrame | pd.DataFrame, pl.DataFrame | pd.DataFrame, dict[str, Any]]:
    """Split dataset chronologically based on TX_DATETIME into Train, Validation, and Test sets.

    Args:
        df: Input DataFrame (must be chronologically sorted).
        train_ratio: Fraction of the time horizon for training (default: 0.70).
        validation_ratio: Fraction of the time horizon for validation (default: 0.15).
        test_ratio: Fraction of the time horizon for testing (default: 0.15).

    Returns:
        tuple: (train_df, val_df, test_df, split_metadata)
    """
    if abs(train_ratio + validation_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    is_polars = isinstance(df, pl.DataFrame)

    if is_polars:
        min_dt = df["TX_DATETIME"].min()
        max_dt = df["TX_DATETIME"].max()
        time_span = max_dt - min_dt

        train_cutoff = min_dt + time_span * train_ratio
        val_cutoff = min_dt + time_span * (train_ratio + validation_ratio)

        train_df = df.filter(pl.col("TX_DATETIME") < train_cutoff)
        val_df = df.filter((pl.col("TX_DATETIME") >= train_cutoff) & (pl.col("TX_DATETIME") < val_cutoff))
        test_df = df.filter(pl.col("TX_DATETIME") >= val_cutoff)

        def get_stats(sub_df: pl.DataFrame, name: str) -> dict[str, Any]:
            n = len(sub_df)
            frauds = int(sub_df["TX_FRAUD"].sum())
            rate = (frauds / n * 100.0) if n > 0 else 0.0
            start = str(sub_df["TX_DATETIME"].min()) if n > 0 else "N/A"
            end = str(sub_df["TX_DATETIME"].max()) if n > 0 else "N/A"
            return {
                "name": name,
                "rows": n,
                "frauds": frauds,
                "fraud_rate_pct": round(rate, 4),
                "start": start,
                "end": end,
            }

        train_stats = get_stats(train_df, "Train")
        val_stats = get_stats(val_df, "Validation")
        test_stats = get_stats(test_df, "Test")

    else:
        min_dt = df["TX_DATETIME"].min()
        max_dt = df["TX_DATETIME"].max()
        time_span = max_dt - min_dt

        train_cutoff = min_dt + time_span * train_ratio
        val_cutoff = min_dt + time_span * (train_ratio + validation_ratio)

        train_df = df[df["TX_DATETIME"] < train_cutoff].copy()
        val_df = df[(df["TX_DATETIME"] >= train_cutoff) & (df["TX_DATETIME"] < val_cutoff)].copy()
        test_df = df[df["TX_DATETIME"] >= val_cutoff].copy()

        def get_stats_pd(sub_df: pd.DataFrame, name: str) -> dict[str, Any]:
            n = len(sub_df)
            frauds = int(sub_df["TX_FRAUD"].sum())
            rate = (frauds / n * 100.0) if n > 0 else 0.0
            start = str(sub_df["TX_DATETIME"].min()) if n > 0 else "N/A"
            end = str(sub_df["TX_DATETIME"].max()) if n > 0 else "N/A"
            return {
                "name": name,
                "rows": n,
                "frauds": frauds,
                "fraud_rate_pct": round(rate, 4),
                "start": start,
                "end": end,
            }

        train_stats = get_stats_pd(train_df, "Train")
        val_stats = get_stats_pd(val_df, "Validation")
        test_stats = get_stats_pd(test_df, "Test")

    split_metadata = {
        "train": train_stats,
        "validation": val_stats,
        "test": test_stats,
        "total_rows": len(df),
        "train_cutoff": str(train_cutoff),
        "validation_cutoff": str(val_cutoff),
    }

    print("\n" + "=" * 80)
    print("CHRONOLOGICAL TIME-BASED DATA SPLIT")
    print("=" * 80)
    print(f"TRAIN:      {train_stats['start']} -> {train_stats['end']}")
    print(f"            Rows: {train_stats['rows']:,} | Frauds: {train_stats['frauds']:,} ({train_stats['fraud_rate_pct']:.4f}%)")
    print(f"VALIDATION: {val_stats['start']} -> {val_stats['end']}")
    print(f"            Rows: {val_stats['rows']:,} | Frauds: {val_stats['frauds']:,} ({val_stats['fraud_rate_pct']:.4f}%)")
    print(f"TEST:       {test_stats['start']} -> {test_stats['end']}")
    print(f"            Rows: {test_stats['rows']:,} | Frauds: {test_stats['frauds']:,} ({test_stats['fraud_rate_pct']:.4f}%)")
    print("=" * 80 + "\n")

    return train_df, val_df, test_df, split_metadata
