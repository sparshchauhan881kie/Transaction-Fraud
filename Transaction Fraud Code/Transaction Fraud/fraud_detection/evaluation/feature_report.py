"""Feature quality report and statistics module (Step 18)."""

from pathlib import Path
import logging
import polars as pl
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def generate_feature_quality_report(
    X: pl.DataFrame,
    y: pl.Series,
    output_csv_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate comprehensive feature quality report.

    Columns:
    - feature_name
    - dtype
    - missing_percentage
    - unique_count
    - mean
    - std
    - min
    - max
    - correlation_with_target (descriptive only - not for feature selection)

    Args:
        X: Feature matrix DataFrame.
        y: Target label series (TX_FRAUD).
        output_csv_path: Optional path to persist the report as CSV.

    Returns:
        Pandas DataFrame containing feature quality statistics.
    """
    logger.info("Computing feature quality statistics across %d features...", len(X.columns))
    n_rows = len(X)
    y_arr = y.to_numpy().astype(np.float64)
    y_std = np.std(y_arr)

    records = []
    for col in X.columns:
        s = X[col]
        dtype_str = str(s.dtype)
        null_count = s.null_count()
        missing_pct = (null_count / n_rows) * 100.0 if n_rows > 0 else 0.0
        n_unique = s.n_unique()

        # Numeric statistics
        s_clean = s.fill_null(0.0)
        mean_val = float(s_clean.mean()) if n_rows > 0 else 0.0
        std_val = float(s_clean.std()) if n_rows > 1 else 0.0
        min_val = float(s_clean.min()) if n_rows > 0 else 0.0
        max_val = float(s_clean.max()) if n_rows > 0 else 0.0

        # Correlation with target
        col_arr = s_clean.to_numpy().astype(np.float64)
        col_std = np.std(col_arr)
        if col_std > 1e-8 and y_std > 1e-8:
            corr = float(np.corrcoef(col_arr, y_arr)[0, 1])
        else:
            corr = 0.0

        records.append({
            "feature_name": col,
            "dtype": dtype_str,
            "missing_percentage": round(missing_pct, 4),
            "unique_count": n_unique,
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "min": round(min_val, 4),
            "max": round(max_val, 4),
            "correlation_with_target": round(corr, 4),
        })

    report_df = pd.DataFrame(records)

    if output_csv_path:
        path = Path(output_csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        report_df.to_csv(path, index=False)
        logger.info("Saved feature quality report to: %s", path)

    return report_df
