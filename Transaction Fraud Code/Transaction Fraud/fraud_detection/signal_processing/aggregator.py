"""Signal Processing Layer (Alert Aggregator): Correlates alerts, calculates composite risk, and creates feedback packages."""

from typing import Any
import numpy as np
from fraud_detection.alerts.alert_types import (
    Alert,
    AlertSeverity,
    AggregatedFeedbackPackage,
)


class SignalProcessingAggregator:
    """Signal Processing Layer / Alert Aggregator.

    Correlates multiple triggered alerts and detection signals into a unified
    AggregatedFeedbackPackage, with composite risk scoring and actionable recommendations.
    """

    SEVERITY_WEIGHTS = {
        AlertSeverity.INFO: 5.0,
        AlertSeverity.LOW: 15.0,
        AlertSeverity.MEDIUM: 35.0,
        AlertSeverity.HIGH: 65.0,
        AlertSeverity.CRITICAL: 90.0,
    }

    SEVERITY_ORDER = {
        AlertSeverity.INFO: 0,
        AlertSeverity.LOW: 1,
        AlertSeverity.MEDIUM: 2,
        AlertSeverity.HIGH: 3,
        AlertSeverity.CRITICAL: 4,
    }

    def __init__(
        self,
        ml_score_weight: float = 0.60,
        rule_score_weight: float = 0.40,
        auto_decline_score: float = 70.0,
        challenge_score: float = 40.0,
        signal_weights: dict[str, float] | None = None,
    ) -> None:
        self.ml_score_weight = ml_score_weight
        self.rule_score_weight = rule_score_weight
        self.auto_decline_score = auto_decline_score
        self.challenge_score = challenge_score
        self.signal_weights = signal_weights or {
            "model_1_amount": 0.20,
            "model_2_terminal": 0.25,
            "model_3_velocity": 0.20,
            "model_4_ensemble": 0.35,
        }

    def aggregate_transaction_signals(
        self,
        transaction_id: int,
        tx_datetime: str,
        customer_id: int,
        terminal_id: int,
        tx_amount: float,
        fraud_probability: float = 0.0,
        alerts: list[Alert] | None = None,
        model_signals: dict[str, float] | None = None,
        entity_context: dict[str, Any] | None = None,
    ) -> AggregatedFeedbackPackage:
        """Correlates all triggered alerts, rule heuristics, and multi-model signals into a unified package."""
        alerts = alerts or []
        model_signals = model_signals or {}

        # 1. Compute Multi-Model Fused Signal Score
        if model_signals:
            s1 = float(model_signals.get("model_1_amount", 0.0))
            s2 = float(model_signals.get("model_2_terminal", 0.0))
            s3 = float(model_signals.get("model_3_velocity", 0.0))
            s4 = float(model_signals.get("model_4_ensemble", fraud_probability))

            w1 = self.signal_weights.get("model_1_amount", 0.20)
            w2 = self.signal_weights.get("model_2_terminal", 0.25)
            w3 = self.signal_weights.get("model_3_velocity", 0.20)
            w4 = self.signal_weights.get("model_4_ensemble", 0.35)

            fused_ml_prob = (w1 * s1) + (w2 * s2) + (w3 * s3) + (w4 * s4)
        else:
            fused_ml_prob = fraud_probability
            model_signals = {
                "model_1_amount": round(fraud_probability * 0.8, 4),
                "model_2_terminal": round(fraud_probability * 0.9, 4),
                "model_3_velocity": round(fraud_probability * 0.7, 4),
                "model_4_ensemble": round(fraud_probability, 4),
            }

        # 2. Identify Model-Driven Alerts vs Heuristic Alerts
        model_alerts = [a for a in alerts if a.model_source.startswith("MODEL_")]
        rule_alerts = [a for a in alerts if not a.model_source.startswith("MODEL_")]
        model_alerts_triggered = [a.alert_name for a in model_alerts]
        model_agreement_cnt = len(model_alerts)

        # 3. Compounding Multi-Model Synergy Bonus
        # When 2+ models agree on an attack, risk multiplies non-linearly
        synergy_bonus = 0.0
        if model_agreement_cnt >= 4:
            synergy_bonus = 30.0
        elif model_agreement_cnt == 3:
            synergy_bonus = 20.0
        elif model_agreement_cnt == 2:
            synergy_bonus = 12.0

        # 4. Heuristic Rule Score
        if rule_alerts:
            sev_scores = [self.SEVERITY_WEIGHTS.get(a.severity, 20.0) for a in rule_alerts]
            max_rule_score = max(sev_scores)
            rest_sum = sum(sev_scores) - max_rule_score
            composite_rule_score = min(100.0, max_rule_score + 0.25 * rest_sum)
        else:
            composite_rule_score = 0.0

        # 5. Composite Risk Score Synthesis
        ml_scaled = fused_ml_prob * 100.0
        if not alerts:
            composite_score = round(ml_scaled * self.ml_score_weight, 2)
            action = "AUTO_APPROVE"
            priority = "P3_LOW"
            highest_sev = AlertSeverity.INFO
            reasons = ["No alert violations detected (All models below threshold)"]
            cats: list[str] = []
        else:
            raw_score = (
                (composite_rule_score * self.rule_score_weight) +
                (ml_scaled * self.ml_score_weight) +
                synergy_bonus
            )
            composite_score = round(min(100.0, max(0.0, raw_score)), 2)

            highest_sev = max(alerts, key=lambda a: self.SEVERITY_ORDER.get(a.severity, 0)).severity

            # Routing Policy
            if composite_score >= self.auto_decline_score or model_agreement_cnt >= 3 or highest_sev == AlertSeverity.CRITICAL:
                action = "AUTO_DECLINE"
                priority = "P0_CRITICAL"
            elif composite_score >= self.challenge_score or model_agreement_cnt >= 2 or highest_sev == AlertSeverity.HIGH:
                action = "STEP_UP_CHALLENGE"
                priority = "P1_HIGH"
            elif composite_score >= 25.0 or model_agreement_cnt >= 1:
                action = "HUMAN_ANALYST_REVIEW"
                priority = "P2_MEDIUM"
            else:
                action = "AUTO_APPROVE"
                priority = "P3_LOW"

            cats = list(dict.fromkeys([a.category.value for a in alerts]))
            reasons = [f"[{a.severity.value}] {a.alert_name}" for a in alerts]

        return AggregatedFeedbackPackage(
            transaction_id=transaction_id,
            tx_datetime=tx_datetime,
            customer_id=customer_id,
            terminal_id=terminal_id,
            tx_amount=tx_amount,
            composite_risk_score=composite_score,
            highest_severity=highest_sev,
            fraud_probability=round(fused_ml_prob, 4),
            recommended_action=action,
            model_signals=model_signals,
            model_alerts_triggered=model_alerts_triggered,
            multi_model_agreement_count=model_agreement_cnt,
            total_alerts_count=len(alerts),
            alert_categories_triggered=cats,
            atomic_alerts=[a.to_dict() for a in alerts],
            correlated_signals={
                "distinct_alert_categories": len(cats),
                "is_multi_alert_correlation": len(alerts) > 1,
                "multi_model_agreement_count": model_agreement_cnt,
                "synergy_bonus_applied": synergy_bonus,
                "model_signals": model_signals,
                "entity_context": entity_context or {},
            },
            reasons=reasons,
            investigation_priority=priority,
        )
