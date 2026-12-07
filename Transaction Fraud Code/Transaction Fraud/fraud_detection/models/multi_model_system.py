"""Multi-Model Intelligence System for Fraud Detection.

Orchestrates multiple specialized models and a global ensemble:
1. Model 1 (Amount Specialist): LightGBM focused on amount anomalies & spend deviations.
2. Model 2 (Terminal Specialist): XGBoost focused on compromised terminals & network risk.
3. Model 3 (Velocity Specialist): LightGBM focused on rapid-fire bursts & cadence acceleration.
4. Model 4 (Global Ensemble): Heterogeneous LightGBM (65%) + XGBoost (35%) on all 109 features.

Each model emits a continuous domain risk signal [0.0, 1.0] and triggers a distinct
atomic Model Alert if its signal crosses its calibrated threshold.
"""

from pathlib import Path
from typing import Any
import json
import logging
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

from fraud_detection.models.ensemble_model import FraudEnsembleModel

logger = logging.getLogger(__name__)


# Feature subsets mapped to specialized domain models
AMOUNT_FEATURE_PATTERNS = [
    "tx_amount", "tx_amount_log", "amount_vs_customer_avg", "amount_vs_customer_median",
    "amount_vs_customer_max", "amount_zscore_customer", "amount_percentile_customer",
    "amount_vs_terminal_avg", "amount_vs_terminal_median", "amount_zscore_terminal",
    "amount_percentile_terminal", "customer_avg_amount_1d", "customer_avg_amount_7d",
    "customer_avg_amount_30d", "customer_median_amount_30d", "customer_std_amount_30d",
    "customer_min_amount_30d", "customer_max_amount_30d", "amount_vs_terminal_avg_30d_ratio",
    "customer_spend_burst_ratio", "terminal_spend_burst_ratio"
]

TERMINAL_FEATURE_PATTERNS = [
    "terminal_fraud_risk_7d_lag7", "terminal_fraud_risk_14d_lag7", "terminal_fraud_risk_28d_lag7",
    "terminal_fraud_count_14d_lag7", "terminal_is_high_risk_7d", "terminal_is_high_risk_14d",
    "new_customer_on_risky_terminal", "amount_anomaly_x_terminal_risk", "is_new_customer_terminal",
    "customer_terminal_degree", "terminal_customer_degree", "terminal_unique_customer_count",
    "customer_terminal_frequency", "customer_terminal_tx_count", "customer_terminal_amount_sum",
    "customer_terminal_avg_amount", "customer_terminal_max_amount", "customer_terminal_relationship_age_days",
    "customer_primary_terminal_ratio", "terminal_tx_count_1h", "terminal_amount_sum_1h",
    "terminal_unique_customers_1h", "terminal_tx_count_6h", "terminal_tx_count_24h",
    "terminal_amount_sum_24h", "terminal_avg_amount_1d", "terminal_unique_customers_24h",
    "terminal_tx_count_7d", "terminal_amount_sum_7d", "terminal_avg_amount_7d",
    "terminal_unique_customers_7d", "terminal_tx_count_30d", "terminal_avg_amount_30d",
    "terminal_customer_turnover_24h", "terminal_customer_turnover_7d"
]

VELOCITY_FEATURE_PATTERNS = [
    "customer_tx_count_1min", "customer_tx_count_5min", "customer_amount_sum_5min",
    "customer_tx_count_15min", "customer_amount_sum_15min", "customer_tx_count_30min",
    "customer_amount_sum_30min", "customer_tx_count_1h", "customer_amount_sum_1h",
    "customer_unique_terminal_count_1h", "customer_tx_count_6h", "customer_amount_sum_6h",
    "customer_tx_count_24h", "customer_amount_sum_24h", "customer_velocity_ratio",
    "customer_amount_velocity_ratio", "customer_velocity_acceleration", "customer_spend_burst_ratio",
    "time_since_customer_tx_seconds", "time_since_customer_tx_minutes", "time_since_customer_tx_hours",
    "customer_avg_inter_tx_seconds", "customer_std_inter_tx_seconds", "customer_transaction_frequency",
    "unusual_customer_hour", "unusual_customer_day", "tx_hour", "tx_minute", "tx_is_weekend"
]


class MultiModelFraudSystem:
    """Federated Multi-Model Intelligence System for Fraud Detection.
    
    Coordinates:
    - Model 1 (Amount Specialist): LightGBM
    - Model 2 (Terminal Specialist): XGBoost
    - Model 3 (Velocity Specialist): LightGBM
    - Model 4 (Global Ensemble): FraudEnsembleModel (LightGBM + XGBoost)
    """

    def __init__(
        self,
        scale_pos_weight: float = 121.8,
        random_state: int = 42,
    ) -> None:
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state

        # Initialize Model 1: Amount Specialist (LightGBM)
        self.model_amount = lgb.LGBMClassifier(
            learning_rate=0.05,
            n_estimators=250,
            max_depth=6,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )

        # Initialize Model 2: Terminal Specialist (XGBoost)
        self.model_terminal = xgb.XGBClassifier(
            learning_rate=0.05,
            n_estimators=250,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=self.scale_pos_weight,
            tree_method="hist",
            random_state=self.random_state,
            n_jobs=-1,
            eval_metric="aucpr",
            early_stopping_rounds=25,
        )

        # Initialize Model 3: Velocity Specialist (LightGBM)
        self.model_velocity = lgb.LGBMClassifier(
            learning_rate=0.05,
            n_estimators=250,
            max_depth=6,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )

        # Initialize Model 4: Global Ensemble
        self.model_ensemble = FraudEnsembleModel(
            scale_pos_weight=self.scale_pos_weight,
            lgb_params={"learning_rate": 0.05, "n_estimators": 250, "max_depth": 8, "num_leaves": 127},
            xgb_params={"learning_rate": 0.05, "n_estimators": 250, "max_depth": 7, "tree_method": "hist"},
            random_state=self.random_state,
        )

        # Feature lists
        self.amount_features: list[str] = []
        self.terminal_features: list[str] = []
        self.velocity_features: list[str] = []
        self.all_features: list[str] = []

        # Domain alert thresholds (calibrated on validation set)
        self.thresholds: dict[str, float] = {
            "model_1_amount": 0.35,
            "model_2_terminal": 0.30,
            "model_3_velocity": 0.35,
            "model_4_ensemble": 0.50,
        }

    def _resolve_feature_subsets(self, all_cols: list[str]) -> None:
        """Filter feature lists based on available columns."""
        self.all_features = all_cols
        self.amount_features = [c for c in AMOUNT_FEATURE_PATTERNS if c in all_cols]
        self.terminal_features = [c for c in TERMINAL_FEATURE_PATTERNS if c in all_cols]
        self.velocity_features = [c for c in VELOCITY_FEATURE_PATTERNS if c in all_cols]

        logger.info(
            "Resolved Feature Subsets: Amount=%d, Terminal=%d, Velocity=%d, Global=%d",
            len(self.amount_features),
            len(self.terminal_features),
            len(self.velocity_features),
            len(self.all_features),
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        all_features: list[str] | None = None,
        early_stopping_rounds: int = 25,
    ) -> "MultiModelFraudSystem":
        """Train all 4 specialized models concurrently."""
        cols = all_features if all_features is not None else list(X_train.columns)
        self._resolve_feature_subsets(cols)

        y_train_arr = np.asarray(y_train)
        y_val_arr = np.asarray(y_val)

        logger.info(">>> Training Model 1: Amount Specialist (LightGBM on %d features)...", len(self.amount_features))
        self.model_amount.fit(
            X_train[self.amount_features],
            y_train_arr,
            eval_set=[(X_val[self.amount_features], y_val_arr)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )

        logger.info(">>> Training Model 2: Terminal Specialist (XGBoost on %d features)...", len(self.terminal_features))
        self.model_terminal.fit(
            X_train[self.terminal_features],
            y_train_arr,
            eval_set=[(X_val[self.terminal_features], y_val_arr)],
            verbose=False,
        )

        logger.info(">>> Training Model 3: Velocity Specialist (LightGBM on %d features)...", len(self.velocity_features))
        self.model_velocity.fit(
            X_train[self.velocity_features],
            y_train_arr,
            eval_set=[(X_val[self.velocity_features], y_val_arr)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )

        logger.info(">>> Training Model 4: Global Ensemble (LightGBM + XGBoost on all %d features)...", len(self.all_features))
        self.model_ensemble.fit(
            X_train[self.all_features],
            y_train_arr,
            X_val[self.all_features],
            y_val_arr,
            feature_names=self.all_features,
            early_stopping_rounds=early_stopping_rounds,
        )

        # Calibrate optimal F1 thresholds on validation set for each model
        self._calibrate_thresholds(X_val, y_val_arr)

        return self

    def _calibrate_thresholds(self, X_val: pd.DataFrame, y_val: np.ndarray) -> None:
        """Find optimal decision threshold maximizing F1 for each model on validation."""
        probs_1 = self.model_amount.predict_proba(X_val[self.amount_features])[:, 1]
        probs_2 = self.model_terminal.predict_proba(X_val[self.terminal_features])[:, 1]
        probs_3 = self.model_velocity.predict_proba(X_val[self.velocity_features])[:, 1]
        probs_4 = self.model_ensemble.predict_proba(X_val[self.all_features])[:, 1]

        for name, probs in [
            ("model_1_amount", probs_1),
            ("model_2_terminal", probs_2),
            ("model_3_velocity", probs_3),
            ("model_4_ensemble", probs_4),
        ]:
            best_th = 0.5
            best_f1 = -1.0
            for th in np.linspace(0.1, 0.9, 81):
                preds = (probs >= th).astype(int)
                f1 = f1_score(y_val, preds, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_th = float(th)
            self.thresholds[name] = round(best_th, 4)
            pr_auc = average_precision_score(y_val, probs)
            logger.info("Model %s: Calibrated Threshold=%.4f (Val F1=%.4f, PR-AUC=%.4f)",
                        name, best_th, best_f1, pr_auc)

    def predict_signals(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Predict continuous signals [0.0, 1.0] for all models across a batch.
        
        Returns:
            dict with keys: 'model_1_amount', 'model_2_terminal', 'model_3_velocity', 'model_4_ensemble'
        """
        s1 = self.model_amount.predict_proba(X[self.amount_features])[:, 1]
        s2 = self.model_terminal.predict_proba(X[self.terminal_features])[:, 1]
        s3 = self.model_velocity.predict_proba(X[self.velocity_features])[:, 1]
        s4 = self.model_ensemble.predict_proba(X[self.all_features])[:, 1]

        return {
            "model_1_amount": np.round(s1, 4),
            "model_2_terminal": np.round(s2, 4),
            "model_3_velocity": np.round(s3, 4),
            "model_4_ensemble": np.round(s4, 4),
        }

    def predict_single_transaction_signals(self, row: dict[str, Any] | pd.Series) -> dict[str, float]:
        """Predict signals for a single transaction dictionary or pandas Series."""
        if isinstance(row, dict):
            df_single = pd.DataFrame([row])
        else:
            df_single = pd.DataFrame([row.to_dict()])

        # Fill any missing columns with 0.0
        for col in self.all_features:
            if col not in df_single.columns:
                df_single[col] = 0.0

        signals = self.predict_signals(df_single)
        return {
            "model_1_amount": float(signals["model_1_amount"][0]),
            "model_2_terminal": float(signals["model_2_terminal"][0]),
            "model_3_velocity": float(signals["model_3_velocity"][0]),
            "model_4_ensemble": float(signals["model_4_ensemble"][0]),
        }

    def save(self, output_path: str | Path) -> None:
        """Persist entire multi-model system artifact to disk."""
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(self, f)
        logger.info("Saved MultiModelFraudSystem to %s", p)

    @classmethod
    def load(cls, model_path: str | Path) -> "MultiModelFraudSystem":
        """Load serialized MultiModelFraudSystem artifact from disk."""
        with open(model_path, "rb") as f:
            system = pickle.load(f)
        logger.info("Loaded MultiModelFraudSystem from %s", model_path)
        return system
