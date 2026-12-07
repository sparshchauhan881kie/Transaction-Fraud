"""Detection Engine / Alerts Layer: Evaluates rules and ML outputs to emit granular alerts."""

from typing import Any
import numpy as np
import pandas as pd
import polars as pl
from fraud_detection.alerts.alert_types import Alert, AlertSeverity, AlertCategory


class AlertEngine:
    """Evaluates transactions against multiple fraud detection rules & ML thresholds

    Emits structured Alert objects for each triggered condition.
    """

    def __init__(
        self,
        high_amount_threshold: float = 220.0,
        amount_median_multiplier: float = 4.0,
        terminal_risk_threshold: float = 0.05,
        velocity_ratio_threshold: float = 3.0,
        ml_high_confidence_threshold: float = 0.39,
        ml_medium_confidence_threshold: float = 0.20,
        model_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.high_amount_threshold = high_amount_threshold
        self.amount_median_multiplier = amount_median_multiplier
        self.terminal_risk_threshold = terminal_risk_threshold
        self.velocity_ratio_threshold = velocity_ratio_threshold
        self.ml_high_confidence_threshold = ml_high_confidence_threshold
        self.ml_medium_confidence_threshold = ml_medium_confidence_threshold
        self.model_thresholds = model_thresholds or {
            "model_1_amount": 0.35,
            "model_2_terminal": 0.30,
            "model_3_velocity": 0.35,
            "model_4_ensemble": 0.50,
        }

    def evaluate_transaction(
        self,
        row: dict[str, Any],
        fraud_prob: float = 0.0,
        model_signals: dict[str, float] | None = None,
    ) -> list[Alert]:
        """Evaluate a single transaction against rules and multi-model signals."""
        alerts: list[Alert] = []
        tx_id = int(row.get("TRANSACTION_ID", 0))
        cust_id = int(row.get("CUSTOMER_ID", 0))
        term_id = int(row.get("TERMINAL_ID", 0))
        dt_str = str(row.get("TX_DATETIME", ""))
        amount = float(row.get("tx_amount", row.get("TX_AMOUNT", 0.0)))

        # Rule 1: High Absolute Amount (Deterministic safety net)
        if amount > self.high_amount_threshold:
            alerts.append(Alert(
                alert_name="HIGH_ABSOLUTE_AMOUNT",
                category=AlertCategory.AMOUNT_ANOMALY,
                severity=AlertSeverity.HIGH if amount > 500 else AlertSeverity.MEDIUM,
                transaction_id=tx_id,
                customer_id=cust_id,
                terminal_id=term_id,
                tx_datetime=dt_str,
                tx_amount=amount,
                rule_id="RULE_001_HIGH_AMOUNT",
                model_source="HEURISTIC_RULE",
                evidence={"amount": amount, "threshold": self.high_amount_threshold},
            ))

        # Rule 2: Amount vs Customer Median Anomaly
        amount_ratio = float(row.get("amount_vs_customer_median", 1.0))
        if amount_ratio > self.amount_median_multiplier:
            alerts.append(Alert(
                alert_name="CUSTOMER_AMOUNT_SURGE",
                category=AlertCategory.AMOUNT_ANOMALY,
                severity=AlertSeverity.CRITICAL if amount_ratio > 8.0 else AlertSeverity.HIGH,
                transaction_id=tx_id,
                customer_id=cust_id,
                terminal_id=term_id,
                tx_datetime=dt_str,
                tx_amount=amount,
                rule_id="RULE_002_AMOUNT_MEDIAN_SURGE",
                model_source="HEURISTIC_RULE",
                evidence={"amount_vs_median_ratio": round(amount_ratio, 2)},
            ))

        # Rule 3: Compromised Terminal Risk
        term_risk = float(row.get("terminal_fraud_risk_7d_lag7", 0.0))
        term_fraud_cnt = float(row.get("terminal_fraud_count_14d_lag7", 0.0))
        if term_risk > self.terminal_risk_threshold or term_fraud_cnt >= 3.0:
            alerts.append(Alert(
                alert_name="COMPROMISED_TERMINAL_SPIKE",
                category=AlertCategory.TERMINAL_RISK,
                severity=AlertSeverity.CRITICAL if term_risk > 0.15 else AlertSeverity.HIGH,
                transaction_id=tx_id,
                customer_id=cust_id,
                terminal_id=term_id,
                tx_datetime=dt_str,
                tx_amount=amount,
                rule_id="RULE_003_TERMINAL_CHARGEBACK_RISK",
                model_source="HEURISTIC_RULE",
                evidence={"terminal_fraud_risk_7d": round(term_risk, 4), "fraud_count_14d": term_fraud_cnt},
            ))

        # Rule 4: Velocity Acceleration Burst
        accel = float(row.get("customer_velocity_acceleration", 0.0))
        vel_ratio = float(row.get("customer_velocity_ratio", 0.0))
        if accel > 3.0 or vel_ratio > self.velocity_ratio_threshold:
            alerts.append(Alert(
                alert_name="RAPID_VELOCITY_BURST",
                category=AlertCategory.VELOCITY_BURST,
                severity=AlertSeverity.HIGH if accel > 5.0 else AlertSeverity.MEDIUM,
                transaction_id=tx_id,
                customer_id=cust_id,
                terminal_id=term_id,
                tx_datetime=dt_str,
                tx_amount=amount,
                rule_id="RULE_004_VELOCITY_ACCELERATION",
                model_source="HEURISTIC_RULE",
                evidence={"velocity_acceleration": round(accel, 2), "velocity_ratio": round(vel_ratio, 2)},
            ))

        # Rule 5: Cross-Risk Interaction
        new_card_risk = float(row.get("new_customer_on_risky_terminal", 0.0))
        if new_card_risk > 0.0:
            alerts.append(Alert(
                alert_name="NEW_CARD_ON_COMPROMISED_POS",
                category=AlertCategory.CROSS_RISK,
                severity=AlertSeverity.HIGH,
                transaction_id=tx_id,
                customer_id=cust_id,
                terminal_id=term_id,
                tx_datetime=dt_str,
                tx_amount=amount,
                rule_id="RULE_005_NEW_CARD_RISKY_TERMINAL",
                model_source="HEURISTIC_RULE",
                evidence={"new_card_on_risky_terminal_score": round(new_card_risk, 4)},
            ))

        # Multi-Model Signal Alerts
        if model_signals:
            s1 = float(model_signals.get("model_1_amount", 0.0))
            s2 = float(model_signals.get("model_2_terminal", 0.0))
            s3 = float(model_signals.get("model_3_velocity", 0.0))
            s4 = float(model_signals.get("model_4_ensemble", fraud_prob))

            th1 = self.model_thresholds.get("model_1_amount", 0.35)
            th2 = self.model_thresholds.get("model_2_terminal", 0.30)
            th3 = self.model_thresholds.get("model_3_velocity", 0.35)
            th4 = self.model_thresholds.get("model_4_ensemble", 0.50)

            # Model 1 Alert: Amount Specialist
            if s1 >= th1:
                alerts.append(Alert(
                    alert_name="ALERT_MODEL1_AMOUNT_SURGE",
                    category=AlertCategory.MODEL_AMOUNT_ALERT,
                    severity=AlertSeverity.CRITICAL if s1 > 0.75 else AlertSeverity.HIGH,
                    transaction_id=tx_id,
                    customer_id=cust_id,
                    terminal_id=term_id,
                    tx_datetime=dt_str,
                    tx_amount=amount,
                    rule_id="MODEL_001_AMOUNT_SPECIALIST",
                    model_source="MODEL_1_AMOUNT",
                    evidence={"signal_score": s1, "threshold": th1, "model": "LightGBM Amount Specialist"},
                ))

            # Model 2 Alert: Terminal Specialist
            if s2 >= th2:
                alerts.append(Alert(
                    alert_name="ALERT_MODEL2_TERMINAL_COMPROMISE",
                    category=AlertCategory.MODEL_TERMINAL_ALERT,
                    severity=AlertSeverity.CRITICAL if s2 > 0.70 else AlertSeverity.HIGH,
                    transaction_id=tx_id,
                    customer_id=cust_id,
                    terminal_id=term_id,
                    tx_datetime=dt_str,
                    tx_amount=amount,
                    rule_id="MODEL_002_TERMINAL_SPECIALIST",
                    model_source="MODEL_2_TERMINAL",
                    evidence={"signal_score": s2, "threshold": th2, "model": "XGBoost Terminal Specialist"},
                ))

            # Model 3 Alert: Velocity Specialist
            if s3 >= th3:
                alerts.append(Alert(
                    alert_name="ALERT_MODEL3_VELOCITY_BURST",
                    category=AlertCategory.MODEL_VELOCITY_ALERT,
                    severity=AlertSeverity.HIGH if s3 > 0.60 else AlertSeverity.MEDIUM,
                    transaction_id=tx_id,
                    customer_id=cust_id,
                    terminal_id=term_id,
                    tx_datetime=dt_str,
                    tx_amount=amount,
                    rule_id="MODEL_003_VELOCITY_SPECIALIST",
                    model_source="MODEL_3_VELOCITY",
                    evidence={"signal_score": s3, "threshold": th3, "model": "LightGBM Velocity Specialist"},
                ))

            # Model 4 Alert: Global Ensemble
            if s4 >= th4:
                alerts.append(Alert(
                    alert_name="ALERT_MODEL4_GLOBAL_ENSEMBLE",
                    category=AlertCategory.MODEL_ENSEMBLE_ALERT,
                    severity=AlertSeverity.CRITICAL if s4 > 0.75 else AlertSeverity.HIGH,
                    transaction_id=tx_id,
                    customer_id=cust_id,
                    terminal_id=term_id,
                    tx_datetime=dt_str,
                    tx_amount=amount,
                    rule_id="MODEL_004_GLOBAL_ENSEMBLE",
                    model_source="MODEL_4_ENSEMBLE",
                    evidence={"signal_score": s4, "threshold": th4, "model": "Heterogeneous LightGBM+XGBoost"},
                ))
            elif s4 >= self.ml_medium_confidence_threshold:
                alerts.append(Alert(
                    alert_name="ML_SUSPICIOUS_RISK_WARNING",
                    category=AlertCategory.ML_DETECTION,
                    severity=AlertSeverity.MEDIUM,
                    transaction_id=tx_id,
                    customer_id=cust_id,
                    terminal_id=term_id,
                    tx_datetime=dt_str,
                    tx_amount=amount,
                    rule_id="RULE_007_ML_MEDIUM_CONFIDENCE",
                    model_source="MODEL_4_ENSEMBLE",
                    evidence={"fraud_probability": round(s4, 4), "threshold": self.ml_medium_confidence_threshold},
                ))
        else:
            # Fallback legacy behavior when only scalar fraud_prob is provided
            if fraud_prob >= self.ml_high_confidence_threshold:
                alerts.append(Alert(
                    alert_name="ML_HIGH_CONFIDENCE_FRAUD",
                    category=AlertCategory.ML_DETECTION,
                    severity=AlertSeverity.CRITICAL,
                    transaction_id=tx_id,
                    customer_id=cust_id,
                    terminal_id=term_id,
                    tx_datetime=dt_str,
                    tx_amount=amount,
                    rule_id="RULE_006_ML_HIGH_CONFIDENCE",
                    model_source="LEGACY_MODEL",
                    evidence={"fraud_probability": round(fraud_prob, 4), "threshold": self.ml_high_confidence_threshold},
                ))
            elif fraud_prob >= self.ml_medium_confidence_threshold:
                alerts.append(Alert(
                    alert_name="ML_SUSPICIOUS_RISK_WARNING",
                    category=AlertCategory.ML_DETECTION,
                    severity=AlertSeverity.MEDIUM,
                    transaction_id=tx_id,
                    customer_id=cust_id,
                    terminal_id=term_id,
                    tx_datetime=dt_str,
                    tx_amount=amount,
                    rule_id="RULE_007_ML_MEDIUM_CONFIDENCE",
                    model_source="LEGACY_MODEL",
                    evidence={"fraud_probability": round(fraud_prob, 4), "threshold": self.ml_medium_confidence_threshold},
                ))

        return alerts
