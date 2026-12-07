"""Three-tier fraud decision routing policy and financial cost-benefit optimizer."""

from typing import Any
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FraudDecisionPolicy:
    """Production 3-Tier fraud routing policy:
    1. Tier 1: Auto-Decline (Hard block)
    2. Tier 2: Step-Up Authentication (SMS OTP / 3D-Secure challenge)
    3. Tier 3: Auto-Approve (Frictionless checkout)
    """

    def __init__(
        self,
        decline_threshold: float = 0.85,
        challenge_threshold: float = 0.35,
        otp_fraud_block_rate: float = 0.95,
        otp_legit_pass_rate: float = 0.92,
        challenge_cost: float = 0.10,
        false_decline_cost: float = 15.0,
    ) -> None:
        self.decline_threshold = decline_threshold
        self.challenge_threshold = challenge_threshold
        self.otp_fraud_block_rate = otp_fraud_block_rate
        self.otp_legit_pass_rate = otp_legit_pass_rate
        self.challenge_cost = challenge_cost
        self.false_decline_cost = false_decline_cost

    def route_transactions(
        self,
        fraud_probabilities: np.ndarray,
    ) -> pd.DataFrame:
        """Route transactions into Auto-Decline, Step-Up Challenge, or Auto-Approve."""
        probs = np.asarray(fraud_probabilities)
        n = len(probs)
        actions = np.full(n, "AUTO_APPROVE", dtype=object)

        challenge_mask = (probs >= self.challenge_threshold) & (probs < self.decline_threshold)
        decline_mask = (probs >= self.decline_threshold)

        actions[challenge_mask] = "STEP_UP_CHALLENGE"
        actions[decline_mask] = "AUTO_DECLINE"

        return pd.DataFrame({
            "fraud_probability": probs,
            "policy_action": actions,
            "is_auto_decline": decline_mask,
            "is_challenge": challenge_mask,
            "is_auto_approve": (probs < self.challenge_threshold),
        })

    def evaluate_financial_impact(
        self,
        fraud_probabilities: np.ndarray,
        true_labels: np.ndarray,
        tx_amounts: np.ndarray,
    ) -> dict[str, Any]:
        """Compute the financial ROI and fraud recovery of the 3-tier policy vs raw thresholding."""
        probs = np.asarray(fraud_probabilities)
        y_true = np.asarray(true_labels)
        amounts = np.asarray(tx_amounts)

        total_tx = len(y_true)
        total_frauds = int(np.sum(y_true == 1))
        total_fraud_dollars = float(np.sum(amounts[y_true == 1]))
        total_legit = int(np.sum(y_true == 0))

        # Tiers
        decline_mask = (probs >= self.decline_threshold)
        challenge_mask = (probs >= self.challenge_threshold) & (probs < self.decline_threshold)
        approve_mask = (probs < self.challenge_threshold)

        # 1. Auto-Decline outcomes
        decline_frauds_caught = int(np.sum((y_true == 1) & decline_mask))
        decline_fraud_dollars = float(np.sum(amounts[(y_true == 1) & decline_mask]))
        decline_false_positives = int(np.sum((y_true == 0) & decline_mask))

        # 2. Challenge outcomes
        challenge_frauds = int(np.sum((y_true == 1) & challenge_mask))
        challenge_frauds_stopped = int(challenge_frauds * self.otp_fraud_block_rate)
        challenge_fraud_dollars_saved = float(np.sum(amounts[(y_true == 1) & challenge_mask]) * self.otp_fraud_block_rate)
        challenge_legit_users = int(np.sum((y_true == 0) & challenge_mask))
        challenge_friction_cost = float((challenge_frauds + challenge_legit_users) * self.challenge_cost)

        # Total Frauds Prevented
        net_frauds_stopped = decline_frauds_caught + challenge_frauds_stopped
        net_fraud_dollars_saved = decline_fraud_dollars + challenge_fraud_dollars_saved
        effective_recall = float(net_frauds_stopped / total_frauds) if total_frauds > 0 else 0.0
        effective_dollar_recovery = float(net_fraud_dollars_saved / total_fraud_dollars) if total_fraud_dollars > 0 else 0.0

        # Losses
        missed_fraud_dollars = total_fraud_dollars - net_fraud_dollars_saved
        false_decline_friction = float(decline_false_positives * self.false_decline_cost)
        total_financial_loss = missed_fraud_dollars + false_decline_friction + challenge_friction_cost

        return {
            "total_transactions": total_tx,
            "total_frauds": total_frauds,
            "total_fraud_exposure_dollars": round(total_fraud_dollars, 2),
            "tier_counts": {
                "auto_decline": int(np.sum(decline_mask)),
                "step_up_challenge": int(np.sum(challenge_mask)),
                "auto_approve": int(np.sum(approve_mask)),
            },
            "tier_percentages": {
                "auto_decline_pct": round(float(np.mean(decline_mask)) * 100, 2),
                "step_up_challenge_pct": round(float(np.mean(challenge_mask)) * 100, 2),
                "auto_approve_pct": round(float(np.mean(approve_mask)) * 100, 2),
            },
            "effective_fraud_prevention": {
                "decline_frauds_stopped": decline_frauds_caught,
                "challenge_frauds_recovered": challenge_frauds_stopped,
                "total_frauds_stopped": net_frauds_stopped,
                "effective_recall": round(effective_recall * 100, 2),
                "dollars_saved": round(net_fraud_dollars_saved, 2),
                "dollar_recovery_rate_pct": round(effective_dollar_recovery * 100, 2),
            },
            "friction_and_costs": {
                "hard_declined_false_positives": decline_false_positives,
                "challenge_friction_legit_users": challenge_legit_users,
                "challenge_cost_total": round(challenge_friction_cost, 2),
                "false_decline_cost_total": round(false_decline_friction, 2),
                "unrecovered_fraud_loss": round(missed_fraud_dollars, 2),
                "net_financial_loss": round(total_financial_loss, 2),
            },
        }
