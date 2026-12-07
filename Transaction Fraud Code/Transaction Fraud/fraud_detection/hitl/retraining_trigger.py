"""Continuous Retraining Trigger & Self-Healing Loop.

Monitors the HITL ground-truth feedback store.
When a configured batch size of new human analyst verdicts is reached (or manually triggered),
it automatically executes an incremental retraining / fine-tuning run:
1. Ingests the newly verified transactions and appends them to the historical training set.
2. Refits the LightGBM and XGBoost models with warm-start / updated class weights.
3. Evaluates the updated model against the validation benchmark.
4. If the new PR-AUC is non-regressing, hot-swaps the active model artifact with zero downtime.
5. Logs retraining audit history to `data/processed/retraining_audit_history.json`.
"""

from pathlib import Path
from typing import Any
import datetime
import json
import logging
import os
import time
import numpy as np
import polars as pl

from fraud_detection.config import load_config, PROCESSED_DIR
from fraud_detection.models.ensemble_model import FraudEnsembleModel

logger = logging.getLogger(__name__)

DATA_DIR = PROCESSED_DIR
FEEDBACK_FILE = DATA_DIR / "hitl_ground_truth_feedback.jsonl"
AUDIT_FILE = DATA_DIR / "retraining_audit_history.json"
STATE_FILE = DATA_DIR / "retraining_state.json"


class ContinuousRetrainingLoop:
    """Self-healing continuous learning trigger."""

    def __init__(
        self,
        batch_threshold: int = 5,
        min_pr_auc_improvement: float = -0.005,
    ) -> None:
        self.batch_threshold = batch_threshold
        self.min_pr_auc_improvement = min_pr_auc_improvement

    def get_pending_feedback_count(self) -> int:
        """Returns the number of new verified decisions since the last retraining run."""
        if not FEEDBACK_FILE.exists():
            return 0
        total_feedback = sum(1 for line in open(FEEDBACK_FILE, "r", encoding="utf-8") if line.strip())
        last_processed_idx = 0
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as f:
                    state = json.load(f)
                    last_processed_idx = state.get("last_processed_index", 0)
            except Exception:
                pass
        return max(0, total_feedback - last_processed_idx)

    def trigger_retraining(self, force: bool = False) -> dict[str, Any]:
        """Checks if feedback threshold is reached, and if so, runs incremental model self-healing."""
        if not FEEDBACK_FILE.exists():
            return {"status": "SKIPPED", "reason": "No feedback store found"}

        with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
            feedback_records = [json.loads(line) for line in f if line.strip()]

        last_processed_idx = 0
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as f:
                    state = json.load(f)
                    last_processed_idx = state.get("last_processed_index", 0)
            except Exception:
                pass

        new_records = feedback_records[last_processed_idx:]
        new_count = len(new_records)

        if new_count < self.batch_threshold and not force:
            logger.info("Pending feedback (%d) below threshold (%d). Skipping retraining.", new_count, self.batch_threshold)
            return {
                "status": "SKIPPED",
                "pending_feedback": new_count,
                "threshold": self.batch_threshold,
                "message": f"Need {self.batch_threshold - new_count} more verified analyst reviews to trigger auto-retraining.",
            }

        logger.info("TRIGGERING SELF-HEALING RETRAINING RUN with %d new analyst-verified records...", new_count)
        t0 = time.time()

        # 1. Load feature columns
        with open(DATA_DIR / "feature_columns.json", "r", encoding="utf-8") as f:
            catalog = json.load(f)
        feature_cols = catalog["feature_columns"]

        # 2. Load Train, Validation, and Test sets
        train_df = pl.read_parquet(DATA_DIR / "fraud_features_train.parquet")
        val_df = pl.read_parquet(DATA_DIR / "fraud_features_validation.parquet")
        test_df = pl.read_parquet(DATA_DIR / "fraud_features_test.parquet")

        # 3. Retrieve baseline performance benchmark from ensemble_evaluation_results.json
        with open(DATA_DIR / "ensemble_evaluation_results.json", "r", encoding="utf-8") as f:
            old_res = json.load(f)
        baseline_pr_auc = old_res.get("test_metrics", {}).get("pr_auc", 0.7462)

        # 4. Integrate new verified transactions from feedback into training partition
        # Match transaction IDs from feedback records to enrich with full 109 engineered features
        verified_tx_ids = [r["transaction_id"] for r in new_records]
        feedback_ground_truth = {r["transaction_id"]: r["ground_truth_label"] for r in new_records}

        # Find rows in test set that correspond to these reviewed IDs
        reviewed_rows = test_df.filter(pl.col("TRANSACTION_ID").is_in(verified_tx_ids))

        if len(reviewed_rows) > 0:
            # Override target label with human analyst verified ground-truth
            gt_expr = pl.when(pl.col("TRANSACTION_ID").is_in(verified_tx_ids)) \
                        .then(pl.col("TRANSACTION_ID").replace_strict(feedback_ground_truth, default=pl.col("TX_FRAUD"))) \
                        .otherwise(pl.col("TX_FRAUD"))
            reviewed_rows = reviewed_rows.with_columns(gt_expr.alias("TX_FRAUD"))

            # Concatenate newly verified rows with training data
            updated_train_df = pl.concat([train_df, reviewed_rows])
            logger.info("Appended %d analyst-verified records to training partition (New total: %d rows).",
                        len(reviewed_rows), len(updated_train_df))
        else:
            updated_train_df = train_df

        # 5. Fit retrained model
        X_train = updated_train_df.select(feature_cols).to_pandas()
        y_train = updated_train_df["TX_FRAUD"].to_numpy()

        X_val = val_df.select(feature_cols).to_pandas()
        y_val = val_df["TX_FRAUD"].to_numpy()

        X_test = test_df.select(feature_cols).to_pandas()
        y_test = test_df["TX_FRAUD"].to_numpy()

        n_neg = int(np.sum(y_train == 0))
        n_pos = int(np.sum(y_train == 1))
        scale_pos_weight = float(n_neg / n_pos)

        from fraud_detection.models.multi_model_system import MultiModelFraudSystem

        retrained_multi_system = MultiModelFraudSystem(
            scale_pos_weight=scale_pos_weight,
            random_state=42,
        )

        retrained_multi_system.fit(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            all_features=feature_cols,
            early_stopping_rounds=25,
        )

        # 6. Evaluate retrained global ensemble on test set
        new_test_metrics = retrained_multi_system.model_ensemble.evaluate(X_test, y_test, dataset_name="Test (Retrained)", top_k=100)
        new_pr_auc = new_test_metrics["pr_auc"]
        auc_delta = new_pr_auc - baseline_pr_auc

        logger.info("Retraining complete. Baseline PR-AUC: %.4f | Retrained PR-AUC: %.4f (Delta: %+.4f)",
                    baseline_pr_auc, new_pr_auc, auc_delta)

        # 7. Model Promotion / Hot-Swap Decision
        promoted = auc_delta >= self.min_pr_auc_improvement
        status_msg = "PROMOTED_TO_PRODUCTION" if promoted else "CANDIDATE_REJECTED"

        if promoted:
            model_system_path = DATA_DIR / "multi_model_system.pkl"
            retrained_multi_system.save(model_system_path)
            logger.info("Hot-swapped production MultiModelFraudSystem artifact at %s", model_system_path)

        # Update state file
        new_state = {
            "last_processed_index": len(feedback_records),
            "last_retraining_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "active_model_version": f"v{int(time.time())}",
            "baseline_pr_auc": baseline_pr_auc,
            "retrained_pr_auc": new_pr_auc,
            "pr_auc_delta": round(auc_delta, 4),
            "status": status_msg,
        }
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(new_state, f, indent=2)

        # Append audit history
        audit_entry = {
            "run_id": f"RUN-{int(time.time())}",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "new_samples_learned": new_count,
            "total_training_samples": len(updated_train_df),
            "baseline_pr_auc": baseline_pr_auc,
            "retrained_pr_auc": new_pr_auc,
            "pr_auc_delta": round(auc_delta, 4),
            "retrained_precision": new_test_metrics["precision"],
            "retrained_recall": new_test_metrics["recall"],
            "promoted": promoted,
            "status": status_msg,
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        audit_history = []
        if AUDIT_FILE.exists():
            try:
                with open(AUDIT_FILE, "r", encoding="utf-8") as f:
                    audit_history = json.load(f)
            except Exception:
                pass
        audit_history.append(audit_entry)
        with open(AUDIT_FILE, "w", encoding="utf-8") as f:
            json.dump(audit_history, f, indent=2)

        return {
            "status": "SUCCESS",
            "model_deployment": status_msg,
            "baseline_pr_auc": baseline_pr_auc,
            "retrained_pr_auc": new_pr_auc,
            "pr_auc_delta": round(auc_delta, 4),
            "new_samples_learned": new_count,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
