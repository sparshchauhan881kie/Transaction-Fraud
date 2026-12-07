"""Fraud scenario sliced evaluation module (Step 23)."""

from typing import Any
import logging
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, average_precision_score

logger = logging.getLogger(__name__)

SCENARIO_NAMES = {
    1: "Scenario 1 (High Amount > 220)",
    2: "Scenario 2 (Compromised Terminal)",
    3: "Scenario 3 (Compromised Customer / Phishing)",
}


def evaluate_fraud_scenarios(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    scenarios: np.ndarray,
) -> dict[int, dict[str, Any]]:
    """Evaluate model detection performance sliced across individual fraud scenarios.

    TX_FRAUD_SCENARIO is strictly used only for post-hoc diagnostic slicing.

    Args:
        y_true: True binary fraud labels (0 or 1).
        y_pred: Predicted binary labels at chosen decision threshold.
        y_prob: Predicted fraud probability scores.
        scenarios: Ground truth fraud scenario integer array (0, 1, 2, 3).

    Returns:
        Dictionary mapping scenario ID to performance metrics.
    """
    results: dict[int, dict[str, Any]] = {}
    legit_mask = scenarios == 0

    print("\n" + "=" * 80)
    print("FRAUD SCENARIO SLICED EVALUATION REPORT")
    print("=" * 80)

    for scenario_id, scenario_name in SCENARIO_NAMES.items():
        scenario_mask = scenarios == scenario_id
        n_scenario_frauds = int(np.sum(scenario_mask))

        if n_scenario_frauds == 0:
            logger.warning("No test transactions found for %s.", scenario_name)
            continue

        # Evaluate on legitimate transactions (scenario 0) + this specific scenario
        subset_mask = legit_mask | scenario_mask
        y_sub_true = (scenarios[subset_mask] == scenario_id).astype(int)
        y_sub_pred = y_pred[subset_mask]
        y_sub_prob = y_prob[subset_mask]

        prec = float(precision_score(y_sub_true, y_sub_pred, zero_division=0))
        rec = float(recall_score(y_sub_true, y_sub_pred, zero_division=0))
        pr_auc = float(average_precision_score(y_sub_true, y_sub_prob))
        detected_count = int(np.sum((y_pred == 1) & scenario_mask))

        results[scenario_id] = {
            "name": scenario_name,
            "fraud_count": n_scenario_frauds,
            "detected_count": detected_count,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "pr_auc": round(pr_auc, 4),
        }

        print(f"--- {scenario_name} ---")
        print(f"  Total Frauds     : {n_scenario_frauds:,}")
        print(f"  Detected Frauds  : {detected_count:,} ({detected_count / n_scenario_frauds * 100:.2f}%)")
        print(f"  Recall           : {rec:.4f}")
        print(f"  Precision        : {prec:.4f}")
        print(f"  PR-AUC           : {pr_auc:.4f}\n")

    print("=" * 80 + "\n")
    return results
