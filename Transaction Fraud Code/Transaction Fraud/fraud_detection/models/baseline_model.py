"""Baseline LightGBM fraud detection model with imbalance handling and metrics (Steps 22 & 24)."""

from typing import Any
import logging
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


class FraudBaselineModel:
    """LightGBM fraud detection classifier tailored for extreme class imbalance."""

    def __init__(
        self,
        learning_rate: float = 0.05,
        n_estimators: int = 300,
        max_depth: int = 7,
        num_leaves: int = 63,
        scale_pos_weight: float = 118.5,
        random_state: int = 42,
    ) -> None:
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state

        self.model = lgb.LGBMClassifier(
            learning_rate=self.learning_rate,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            num_leaves=self.num_leaves,
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.best_threshold: float = 0.5
        self.feature_names: list[str] = []

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray,
        y_val: pd.Series | np.ndarray,
        feature_names: list[str] | None = None,
        early_stopping_rounds: int = 30,
    ) -> "FraudBaselineModel":
        """Fit the LightGBM classifier with early stopping on the validation set."""
        if feature_names is not None:
            self.feature_names = feature_names
        elif isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)

        callbacks = [
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ]

        logger.info("Training LightGBM baseline with scale_pos_weight=%.2f...", self.scale_pos_weight)
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="average_precision",
            callbacks=callbacks,
        )

        # Optimize decision threshold on validation set
        val_probs = self.model.predict_proba(X_val)[:, 1]
        self.best_threshold = self._find_optimal_threshold(y_val, val_probs)
        logger.info("Optimal F1 decision threshold found on validation set: %.4f", self.best_threshold)

        return self

    def _find_optimal_threshold(self, y_true: np.ndarray, y_probs: np.ndarray) -> float:
        """Find the probability threshold that maximizes F1 score on validation data."""
        y_true_arr = np.asarray(y_true)
        best_th = 0.5
        best_f1 = -1.0

        for th in np.linspace(0.05, 0.95, 91):
            preds = (y_probs >= th).astype(int)
            f1 = f1_score(y_true_arr, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)

        return best_th

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict probability of fraud."""
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float | None = None) -> np.ndarray:
        """Predict binary fraud label using optimal threshold."""
        th = threshold if threshold is not None else self.best_threshold
        probs = self.predict_proba(X)
        return (probs >= th).astype(int)

    def evaluate(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        dataset_name: str = "Test",
        top_k: int = 100,
        tx_days: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Comprehensive fraud evaluation metrics."""
        y_true = np.asarray(y)
        y_probs = self.predict_proba(X)
        y_preds = (y_probs >= self.best_threshold).astype(int)

        pr_auc = float(average_precision_score(y_true, y_probs))
        roc_auc = float(roc_auc_score(y_true, y_probs))
        prec = float(precision_score(y_true, y_preds, zero_division=0))
        rec = float(recall_score(y_true, y_preds, zero_division=0))
        f1 = float(f1_score(y_true, y_preds, zero_division=0))

        tn, fp, fn, tp = confusion_matrix(y_true, y_preds).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        fraud_detection_rate = rec  # Recall is standard fraud detection rate

        # Precision@Top-K
        k = min(top_k, len(y_true))
        top_k_idx = np.argsort(y_probs)[-k:]
        prec_at_k = float(np.mean(y_true[top_k_idx]))

        # Daily Card-Precision@100 (if days array provided)
        daily_prec_k = []
        if tx_days is not None:
            unique_days = np.unique(tx_days)
            for d in unique_days:
                mask = tx_days == d
                day_y = y_true[mask]
                day_probs = y_probs[mask]
                if len(day_y) >= top_k:
                    day_top_idx = np.argsort(day_probs)[-top_k:]
                    daily_prec_k.append(float(np.mean(day_y[day_top_idx])))
        avg_daily_prec_100 = float(np.mean(daily_prec_k)) if daily_prec_k else prec_at_k

        metrics = {
            "dataset": dataset_name,
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "fraud_detection_rate": round(fraud_detection_rate, 4),
            "false_positive_rate": round(fpr, 6),
            "false_negative_rate": round(fnr, 6),
            "precision_at_top_k": round(prec_at_k, 4),
            "avg_daily_precision_at_100": round(avg_daily_prec_100, 4),
            "confusion_matrix": {
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
            },
            "threshold_used": round(self.best_threshold, 4),
        }

        print("\n" + "=" * 80)
        print(f"MODEL PERFORMANCE EVALUATION: {dataset_name.upper()} SET")
        print("=" * 80)
        print(f"PR-AUC (Avg Precision)      : {pr_auc:.4f}")
        print(f"ROC-AUC                     : {roc_auc:.4f}")
        print(f"Optimal Decision Threshold  : {self.best_threshold:.4f}")
        print(f"Precision                   : {prec:.4f}")
        print(f"Recall (Fraud Detection Rate): {rec:.4f}")
        print(f"F1-Score                    : {f1:.4f}")
        print(f"Precision @ Top-{k} Alerts  : {prec_at_k:.4f}")
        if daily_prec_k:
            print(f"Avg Daily Precision @ 100   : {avg_daily_prec_100:.4f}")
        print(f"False Positive Rate (FPR)   : {fpr:.6f} ({fp:,} false alarms)")
        print(f"False Negative Rate (FNR)   : {fnr:.6f} ({fn:,} missed frauds)")
        print(f"Confusion Matrix            : TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")
        print("=" * 80 + "\n")

        return metrics

    def get_feature_importance(
        self,
        feature_families: dict[str, list[str]] | None = None,
        top_n: int = 30,
    ) -> pd.DataFrame:
        """Extract gain and split feature importances and map them to feature families."""
        names = self.feature_names if self.feature_names else [f"f_{i}" for i in range(self.model.n_features_in_)]
        gains = self.model.booster_.feature_importance(importance_type="gain")
        splits = self.model.booster_.feature_importance(importance_type="split")

        family_map = {}
        if feature_families:
            for fam, cols in feature_families.items():
                for c in cols:
                    family_map[c] = fam

        df_imp = pd.DataFrame({
            "feature": names,
            "family": [family_map.get(c, "Other") for c in names],
            "importance_gain": gains,
            "importance_split": splits,
        }).sort_values(by="importance_gain", ascending=False).reset_index(drop=True)

        return df_imp.head(top_n)
