"""Production-grade LightGBM + XGBoost Ensemble Model for Fraud Detection."""

from typing import Any
import logging
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


class FraudEnsembleModel:
    """Ensemble model blending leaf-wise LightGBM and depth-wise XGBoost classifiers.
    
    Combines heterogeneous gradient-boosted decision trees to maximize PR-AUC,
    stabilize decision boundaries under extreme class imbalance, and reduce variance.
    """

    def __init__(
        self,
        scale_pos_weight: float = 121.8,
        lgb_params: dict[str, Any] | None = None,
        xgb_params: dict[str, Any] | None = None,
        random_state: int = 42,
    ) -> None:
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state

        # LightGBM configuration
        _lgb_defaults = {
            "learning_rate": 0.03,
            "n_estimators": 400,
            "max_depth": 8,
            "num_leaves": 127,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": self.scale_pos_weight,
            "random_state": self.random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        if lgb_params:
            _lgb_defaults.update(lgb_params)
        self.lgb_model = lgb.LGBMClassifier(**_lgb_defaults)

        # XGBoost configuration
        _xgb_defaults = {
            "learning_rate": 0.03,
            "n_estimators": 400,
            "max_depth": 7,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": self.scale_pos_weight,
            "tree_method": "hist",
            "random_state": self.random_state,
            "n_jobs": -1,
            "eval_metric": "aucpr",
            "early_stopping_rounds": 30,
        }
        if xgb_params:
            _xgb_defaults.update(xgb_params)
        self.xgb_model = xgb.XGBClassifier(**_xgb_defaults)

        self.lgb_weight: float = 0.65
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
    ) -> "FraudEnsembleModel":
        """Fit both LightGBM and XGBoost and find the optimal blending weight on validation."""
        if feature_names is not None:
            self.feature_names = feature_names
        elif isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)

        y_train_arr = np.asarray(y_train)
        y_val_arr = np.asarray(y_val)

        logger.info("1/3 Fitting LightGBM component...")
        self.lgb_model.fit(
            X_train,
            y_train_arr,
            eval_set=[(X_val, y_val_arr)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )

        logger.info("2/3 Fitting XGBoost component...")
        self.xgb_model.fit(
            X_train,
            y_train_arr,
            eval_set=[(X_val, y_val_arr)],
            verbose=False,
        )

        logger.info("3/3 Optimizing ensemble blending weights on validation set...")
        val_probs_lgb = self.lgb_model.predict_proba(X_val)[:, 1]
        val_probs_xgb = self.xgb_model.predict_proba(X_val)[:, 1]

        best_pr = -1.0
        best_w = 0.5
        for w in np.linspace(0.0, 1.0, 41):
            blended = w * val_probs_lgb + (1.0 - w) * val_probs_xgb
            pr = average_precision_score(y_val_arr, blended)
            if pr > best_pr:
                best_pr = pr
                best_w = float(w)

        self.lgb_weight = best_w
        logger.info("Optimal ensemble weights: LightGBM=%.2f, XGBoost=%.2f (Val PR-AUC=%.4f)",
                    self.lgb_weight, 1.0 - self.lgb_weight, best_pr)

        # Optimize decision threshold for F1 on validation set
        val_blend = self.lgb_weight * val_probs_lgb + (1.0 - self.lgb_weight) * val_probs_xgb
        self.best_threshold = self._find_optimal_threshold(y_val_arr, val_blend)
        logger.info("Optimal decision threshold: %.4f", self.best_threshold)

        return self

    def _find_optimal_threshold(self, y_true: np.ndarray, y_probs: np.ndarray) -> float:
        """Find probability cutoff maximizing F1 score."""
        best_th = 0.5
        best_f1 = -1.0
        for th in np.linspace(0.05, 0.95, 91):
            preds = (y_probs >= th).astype(int)
            f1 = f1_score(y_true, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
        return best_th

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return blended fraud probabilities [P(non-fraud), P(fraud)]."""
        lgb_p = self.lgb_model.predict_proba(X)[:, 1]
        xgb_p = self.xgb_model.predict_proba(X)[:, 1]
        p_fraud = self.lgb_weight * lgb_p + (1.0 - self.lgb_weight) * xgb_p
        return np.column_stack([1.0 - p_fraud, p_fraud])

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float | None = None) -> np.ndarray:
        """Return binary fraud predictions using the specified or optimal threshold."""
        th = self.best_threshold if threshold is None else threshold
        probs = self.predict_proba(X)[:, 1]
        return (probs >= th).astype(int)

    def evaluate(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        threshold: float | None = None,
        top_k: int = 100,
        dataset_name: str = "Evaluation",
    ) -> dict[str, Any]:
        """Compute standard industry fraud evaluation metrics."""
        th = self.best_threshold if threshold is None else threshold
        y_arr = np.asarray(y)
        probs = self.predict_proba(X)[:, 1]
        preds = (probs >= th).astype(int)

        pr_auc = float(average_precision_score(y_arr, probs))
        roc_auc = float(roc_auc_score(y_arr, probs))
        prec = float(precision_score(y_arr, preds, zero_division=0))
        rec = float(recall_score(y_arr, preds, zero_division=0))
        f1 = float(f1_score(y_arr, preds, zero_division=0))

        cm = confusion_matrix(y_arr, preds)
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

        # Precision@Top-K
        top_k_indices = np.argsort(probs)[::-1][:top_k]
        prec_at_k = float(np.mean(y_arr[top_k_indices]))

        return {
            "dataset": dataset_name,
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "fraud_detection_rate": round(rec, 4),
            "false_positive_rate": round(fpr, 6),
            "false_negative_rate": round(fnr, 6),
            "precision_at_top_k": round(prec_at_k, 4),
            "confusion_matrix": {
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "true_positives": tp,
            },
            "threshold_used": round(th, 4),
            "lgb_weight": round(self.lgb_weight, 2),
            "xgb_weight": round(1.0 - self.lgb_weight, 2),
        }
