"""Automated feature leakage audit module (Step 17)."""

from typing import Any
import logging
import polars as pl

logger = logging.getLogger(__name__)


class DataLeakageError(Exception):
    """Raised when data or label leakage is detected in feature matrix."""
    pass


def run_leakage_audit(
    X: pl.DataFrame,
    meta: pl.DataFrame,
    train_meta: pl.DataFrame | None = None,
    val_meta: pl.DataFrame | None = None,
    test_meta: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute rigorous automated verification against data, target, and temporal leakage.

    Audits:
    1. TX_FRAUD absent from feature matrix X
    2. TX_FRAUD_SCENARIO absent from feature matrix X
    3. TRANSACTION_ID, CUSTOMER_ID, TERMINAL_ID absent from X
    4. Cold-start customer contamination: customer's first transaction has 0 prior counts/sums
    5. Cold-start terminal contamination: terminal's first transaction has 0 prior counts/sums
    6. Chronological partition isolation: zero temporal overlap between train, val, and test

    Args:
        X: Engineered feature matrix.
        meta: Metadata containing raw timestamps, IDs, and target labels.
        train_meta: Optional train partition metadata.
        val_meta: Optional validation partition metadata.
        test_meta: Optional test partition metadata.

    Returns:
        Structured audit report dictionary.

    Raises:
        DataLeakageError: If any leakage condition is violated.
    """
    logger.info("Executing automated 6-point leakage audit...")
    columns = set(X.columns)

    # Check 1: Target label in X
    target_in_X = "TX_FRAUD" in columns
    # Check 2: Fraud scenario in X
    scenario_in_X = "TX_FRAUD_SCENARIO" in columns
    # Check 3: Raw IDs in X
    ids_in_X = list(set(["TRANSACTION_ID", "CUSTOMER_ID", "TERMINAL_ID"]) & columns)

    # Check 4: Cold-start customer contamination
    # For every customer's very first transaction, past counts must be strictly 0
    # Group by CUSTOMER_ID and take the first row
    first_cust_tx_indices = (
        meta.with_columns(pl.int_range(0, pl.len()).alias("__idx__"))
        .group_by("CUSTOMER_ID", maintain_order=True)
        .first()["__idx__"]
    )

    X_first_cust = X[first_cust_tx_indices]
    cust_cnt_1h_max = int(X_first_cust["customer_tx_count_1h"].max())
    cust_cnt_24h_max = int(X_first_cust["customer_tx_count_24h"].max())
    cust_cnt_30d_max = int(X_first_cust["customer_tx_count_30d"].max())
    cust_sum_30d_max = float(X_first_cust["customer_amount_sum_30d"].max())

    cust_leakage = (
        cust_cnt_1h_max > 0 or cust_cnt_24h_max > 0 or cust_cnt_30d_max > 0 or cust_sum_30d_max > 0.0
    )

    # Check 5: Cold-start terminal contamination
    first_term_tx_indices = (
        meta.with_columns(pl.int_range(0, pl.len()).alias("__idx__"))
        .group_by("TERMINAL_ID", maintain_order=True)
        .first()["__idx__"]
    )
    X_first_term = X[first_term_tx_indices]
    term_cnt_1h_max = int(X_first_term["terminal_tx_count_1h"].max())
    term_cnt_24h_max = int(X_first_term["terminal_tx_count_24h"].max())
    term_cnt_30d_max = int(X_first_term["terminal_tx_count_30d"].max())

    term_leakage = (term_cnt_1h_max > 0 or term_cnt_24h_max > 0 or term_cnt_30d_max > 0)

    # Check 6: Chronological partition boundaries
    temporal_overlap = False
    train_max_dt, val_min_dt, val_max_dt, test_min_dt = None, None, None, None
    if train_meta is not None and val_meta is not None and test_meta is not None:
        train_max_dt = train_meta["TX_DATETIME"].max()
        val_min_dt = val_meta["TX_DATETIME"].min()
        val_max_dt = val_meta["TX_DATETIME"].max()
        test_min_dt = test_meta["TX_DATETIME"].min()

        if train_max_dt >= val_min_dt or val_max_dt >= test_min_dt:
            temporal_overlap = True

    # Compile report
    passed = (
        not target_in_X
        and not scenario_in_X
        and len(ids_in_X) == 0
        and not cust_leakage
        and not term_leakage
        and not temporal_overlap
    )

    report: dict[str, Any] = {
        "status": "PASSED" if passed else "FAILED",
        "check_1_target_in_features": target_in_X,
        "check_2_scenario_in_features": scenario_in_X,
        "check_3_raw_ids_in_features": ids_in_X,
        "check_4_customer_cold_start_leakage": {
            "has_leakage": cust_leakage,
            "max_prior_1h_at_first_tx": cust_cnt_1h_max,
            "max_prior_24h_at_first_tx": cust_cnt_24h_max,
            "max_prior_30d_at_first_tx": cust_cnt_30d_max,
            "max_prior_sum_30d_at_first_tx": cust_sum_30d_max,
        },
        "check_5_terminal_cold_start_leakage": {
            "has_leakage": term_leakage,
            "max_prior_1h_at_first_tx": term_cnt_1h_max,
            "max_prior_24h_at_first_tx": term_cnt_24h_max,
            "max_prior_30d_at_first_tx": term_cnt_30d_max,
        },
        "check_6_chronological_overlap": {
            "has_overlap": temporal_overlap,
            "train_max_dt": str(train_max_dt) if train_max_dt else None,
            "val_min_dt": str(val_min_dt) if val_min_dt else None,
            "val_max_dt": str(val_max_dt) if val_max_dt else None,
            "test_min_dt": str(test_min_dt) if test_min_dt else None,
        },
    }

    print("\n" + "=" * 80)
    print("DATA & FEATURE LEAKAGE AUDIT REPORT")
    print("=" * 80)
    print(f"1. Target (TX_FRAUD) in X           : {'FAIL (LEAKAGE DETECTED!)' if target_in_X else 'PASS (Absent)'}")
    print(f"2. Scenario (TX_FRAUD_SCENARIO) in X: {'FAIL (LEAKAGE DETECTED!)' if scenario_in_X else 'PASS (Absent)'}")
    print(f"3. Raw Entity IDs in X              : {'FAIL ' + str(ids_in_X) if ids_in_X else 'PASS (None)'}")
    print(f"4. Customer Rolling Cold-Start      : {'FAIL (Current tx leaked!)' if cust_leakage else 'PASS (Strictly 0 prior events)'}")
    print(f"5. Terminal Rolling Cold-Start      : {'FAIL (Current tx leaked!)' if term_leakage else 'PASS (Strictly 0 prior events)'}")
    print(f"6. Temporal Partition Isolation     : {'FAIL (Time overlap detected!)' if temporal_overlap else 'PASS (Strictly monotonic)'}")
    print(f"FINAL AUDIT RESULT                  : {report['status']}")
    print("=" * 80 + "\n")

    if not passed:
        raise DataLeakageError(f"Critical Leakage Audit Failed: {report}")

    logger.info("Leakage audit passed successfully with zero violations.")
    return report
