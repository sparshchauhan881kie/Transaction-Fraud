"""Data loader supporting both Pickle (.pkl) and Parquet (.parquet) formats."""

import logging
from pathlib import Path
import polars as pl
import pandas as pd

from fraud_detection.config import DATA_DIR

logger = logging.getLogger(__name__)


def load_raw_data(
    file_path: str | Path | None = None,
    prefer_parquet: bool = True,
    as_polars: bool = True,
) -> pl.DataFrame | pd.DataFrame:
    """Load the raw transactions dataset from disk.

    Args:
        file_path: Explicit path to .pkl or .parquet file. If None, uses defaults.
        prefer_parquet: If True and parquet file exists, load parquet for 100x speed.
        as_polars: If True, returns a Polars DataFrame; otherwise Pandas DataFrame.

    Returns:
        DataFrame containing loaded raw transactions.
    """
    if file_path is None:
        parquet_default = DATA_DIR / "fraud_transactions_all.parquet"
        pkl_default = DATA_DIR / "fraud_transactions_all.pkl"

        if prefer_parquet and parquet_default.exists():
            target_path = parquet_default
        elif pkl_default.exists():
            target_path = pkl_default
        else:
            raise FileNotFoundError(
                f"Neither default parquet ({parquet_default}) nor pkl ({pkl_default}) was found."
            )
    else:
        target_path = Path(file_path)
        if not target_path.exists():
            raise FileNotFoundError(f"Specified dataset file not found: {target_path}")

    logger.info("Loading transaction dataset from: %s", target_path)

    if target_path.suffix == ".parquet":
        if as_polars:
            df = pl.read_parquet(target_path)
        else:
            df = pd.read_parquet(target_path)
    elif target_path.suffix == ".pkl":
        # Load via pandas
        df_pd = pd.read_pickle(target_path)
        if as_polars:
            df = pl.from_pandas(df_pd)
        else:
            df = df_pd
    else:
        raise ValueError(f"Unsupported file format '{target_path.suffix}'. Expected .pkl or .parquet.")

    logger.info("Successfully loaded %s transactions with %s columns.", f"{len(df):,}", len(df.columns))
    return df
