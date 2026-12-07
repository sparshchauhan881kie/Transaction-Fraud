"""Human-AI Collaboration (HITL) Engine & Workflow Orchestrator.

Implements the unified feedback review interface, analyst decisioning,
end-user notification triggering, and continuous retraining loop persistence.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import datetime
import json
import logging

from fraud_detection.messaging.notification_service import (
    NotificationService,
    NotificationChannel,
)
from fraud_detection.config import PROCESSED_DIR

logger = logging.getLogger(__name__)


@dataclass
class HITLReviewDecision:
    """Decision record submitted by the Human Fraud Analyst."""
    decision_id: str = ""
    package_id: str = ""
    transaction_id: int = 0
    analyst_id: str = "analyst_yash"
    analyst_verdict: str = "CONFIRM_FRAUD"  # CONFIRM_FRAUD, APPROVE_LEGITIMATE, REQUEST_OTP
    analyst_notes: str = ""
    ai_recommendation: str = ""
    ai_concurrence: bool = True
    ground_truth_label: int = 1  # 1 for fraud, 0 for legitimate
    reviewed_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AIReviewerComponent:
    """Automated AI Reviewer synthesizing ML probability, entity history, and rules."""

    def evaluate_package(self, package: dict[str, Any]) -> dict[str, Any]:
        """Provides AI synthesis and recommendation to assist the human fraud analyst."""
        score = package.get("composite_risk_score", 0.0)
        prob = package.get("fraud_probability", 0.0)
        alerts_count = package.get("total_alerts_count", 0)

        if prob >= 0.70 or score >= 80.0:
            rec = "CONFIRM_FRAUD"
            conf = "HIGH"
            rationale = "Multiple severe risk indicators corroborated by high-confidence ML probability."
        elif prob >= 0.35 or score >= 45.0:
            rec = "REQUEST_OTP"
            conf = "MEDIUM"
            rationale = "Suspicious behavioral deviations detected; 2-factor authentication recommended."
        else:
            rec = "APPROVE_LEGITIMATE"
            conf = "LOW"
            rationale = "Risk indicators appear to be benign behavioral outliers."

        return {
            "ai_recommended_action": rec,
            "confidence_level": conf,
            "rationale": rationale,
            "suggested_ground_truth": 1 if rec == "CONFIRM_FRAUD" else 0,
        }


class HITLWorkflowOrchestrator:
    """Orchestrates the Human-AI Collaboration Review Loop and downstream customer communications."""

    def __init__(
        self,
        notification_service: NotificationService | None = None,
        feedback_store_path: Path | str | None = None,
    ) -> None:
        self.notifier = notification_service or NotificationService()
        self.ai_reviewer = AIReviewerComponent()
        self.feedback_store_path = Path(feedback_store_path) if feedback_store_path else (PROCESSED_DIR / "hitl_ground_truth_feedback.jsonl")
        self.feedback_store_path.parent.mkdir(parents=True, exist_ok=True)

    def trigger_investigation(
        self,
        package_dict: dict[str, Any],
        analyst_contact: str = "analyst@example.com",
        channel: NotificationChannel = NotificationChannel.EMAIL,
    ) -> dict[str, Any]:
        """Step 1: Enriches package with AI Reviewer assessment and notifies Fraud Analyst."""
        ai_assessment = self.ai_reviewer.evaluate_package(package_dict)
        package_dict["ai_assessment"] = ai_assessment

        msg = self.notifier.send_analyst_review_alert(
            analyst_contact=analyst_contact,
            package_dict=package_dict,
            channel=channel,
        )

        return {
            "status": "AWAITING_HUMAN_APPROVAL",
            "package_id": package_dict.get("package_id"),
            "transaction_id": package_dict.get("transaction_id"),
            "ai_recommendation": ai_assessment["ai_recommended_action"],
            "notification_sent": msg.to_dict(),
        }

    def process_analyst_decision(
        self,
        package_dict: dict[str, Any],
        analyst_verdict: str,
        analyst_notes: str = "",
        analyst_id: str = "analyst_yash",
        customer_contact: str = "customer@domain.com",
        customer_channel: NotificationChannel = NotificationChannel.EMAIL,
    ) -> dict[str, Any]:
        """Step 2 & 3: Records analyst decision, triggers customer notification, and saves ground-truth."""
        tx_id = package_dict.get("transaction_id", 0)
        amount = package_dict.get("tx_amount", 0.0)
        pkg_id = package_dict.get("package_id", "")
        ai_rec = package_dict.get("ai_assessment", {}).get("ai_recommended_action", "CONFIRM_FRAUD")

        # Determine ground truth label for continuous learning loop
        gt_label = 1 if analyst_verdict in ("CONFIRM_FRAUD", "DECLINE") else 0

        decision = HITLReviewDecision(
            decision_id=f"DEC-{pkg_id[4:] if pkg_id.startswith('AFP-') else pkg_id}",
            package_id=pkg_id,
            transaction_id=tx_id,
            analyst_id=analyst_id,
            analyst_verdict=analyst_verdict,
            analyst_notes=analyst_notes,
            ai_recommendation=ai_rec,
            ai_concurrence=(analyst_verdict == ai_rec),
            ground_truth_label=gt_label,
        )

        # 1. Dispatch final message to end customer / user
        user_msg = self.notifier.send_customer_decision_notification(
            customer_contact=customer_contact,
            transaction_id=tx_id,
            amount=amount,
            final_decision=analyst_verdict,
            channel=customer_channel,
        )

        # 2. Persist to Continuous Retraining Feedback Store
        feedback_record = {
            **decision.to_dict(),
            "transaction_metadata": {
                "customer_id": package_dict.get("customer_id"),
                "terminal_id": package_dict.get("terminal_id"),
                "tx_amount": amount,
                "tx_datetime": package_dict.get("tx_datetime"),
                "composite_risk_score": package_dict.get("composite_risk_score"),
                "ml_probability": package_dict.get("fraud_probability"),
            },
        }

        with open(self.feedback_store_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(feedback_record) + "\n")

        logger.info("HITL Decision recorded for Txn #%s. Ground-truth label %d saved to feedback store.", tx_id, gt_label)

        return {
            "status": "COMPLETED",
            "decision": decision.to_dict(),
            "user_notification": user_msg.to_dict(),
            "retraining_feedback_recorded": True,
        }
