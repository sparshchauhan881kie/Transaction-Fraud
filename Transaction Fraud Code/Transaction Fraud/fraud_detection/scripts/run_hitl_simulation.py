"""Simulation runner demonstrating the complete Human-AI Collaboration (HITL) Loop.

1. Picks suspicious transactions requiring review from the test set.
2. Sends the Fraud Analyst an investigation alert via Email and SMS.
3. Simulates the Analyst reviewing the evidence and submitting an approval/decline decision.
4. Automatically triggers the final outcome notification to the end customer (SMS/Email).
5. Appends the analyst-verified ground-truth feedback into the Continuous Retraining Loop.
"""

from pathlib import Path
import json
import logging
import sys
import time

from fraud_detection.hitl.hitl_engine import HITLWorkflowOrchestrator
from fraud_detection.messaging.notification_service import (
    NotificationService,
    NotificationChannel,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
from fraud_detection.config import PROCESSED_DIR

logger = logging.getLogger("hitl_simulation")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logger.info("Starting Human-AI Collaboration (HITL) & Messaging Simulation...")

    processed_dir = PROCESSED_DIR
    sample_pkg_file = processed_dir / "sample_feedback_packages.json"

    if not sample_pkg_file.exists():
        logger.error("Sample feedback packages not found at %s. Please run run_signal_processing.py first.", sample_pkg_file)
        return

    with open(sample_pkg_file, "r", encoding="utf-8") as f:
        packages = json.load(f)

    logger.info("Loaded %d candidate feedback packages from Signal Processing Layer.", len(packages))

    orchestrator = HITLWorkflowOrchestrator()

    # We will simulate 3 representative review cases:
    # Case 1: High-confidence fraud confirmed by Analyst -> Customer notified of Block
    # Case 2: Borderline alert marked as legitimate false alarm -> Customer notified of Approval
    # Case 3: Medium-risk alert requiring step-up OTP -> Customer notified with OTP challenge

    simulated_cases = [
        {
            "package_index": 0,
            "analyst_verdict": "CONFIRM_FRAUD",
            "analyst_notes": "Confirmed compromised terminal and amount surge 6.6x over cardholder baseline.",
            "analyst_channel": NotificationChannel.EMAIL,
            "customer_channel": NotificationChannel.SMS,
            "analyst_contact": "analyst@example.com",
            "customer_contact": "+1-555-019-2834",
        },
        {
            "package_index": 1,
            "analyst_verdict": "APPROVE_LEGITIMATE",
            "analyst_notes": "Customer confirmed legitimate authorized high-value electronics purchase.",
            "analyst_channel": NotificationChannel.EMAIL,
            "customer_channel": NotificationChannel.SMS,
            "analyst_contact": "analyst@example.com",
            "customer_contact": "+1-555-018-9921",
        },
        {
            "package_index": 2,
            "analyst_verdict": "REQUEST_OTP",
            "analyst_notes": "Unusual velocity burst observed. Triggering dynamic step-up challenge.",
            "analyst_channel": NotificationChannel.EMAIL,
            "customer_channel": NotificationChannel.SMS,
            "analyst_contact": "analyst@example.com",
            "customer_contact": "+1-555-019-4829",
        },
    ]

    for idx, case in enumerate(simulated_cases, start=1):
        pkg = packages[case["package_index"]]
        tx_id = pkg["transaction_id"]
        amt = pkg["tx_amount"]
        logger.info("\n" + "="*70)
        logger.info(f"--- HITL REVIEW CASE {idx}: Transaction #{tx_id} (${amt:,.2f}) ---")
        logger.info("="*70)

        # Step 1: System sends investigation alert to Analyst (Email / SMS)
        logger.info(f"[STAGE 1: ALERTS DISPATCH] Notifying Fraud Analyst via {case['analyst_channel'].value}...")
        inv_result = orchestrator.trigger_investigation(
            package_dict=pkg,
            analyst_contact=case["analyst_contact"],
            channel=case["analyst_channel"],
        )
        print("\n>>> OUTGOING ANALYST INVESTIGATION ALERT:")
        print(inv_result["notification_sent"]["body_text"])

        # Step 2: Analyst provides decision/approval
        time.sleep(0.5)
        logger.info(f"\n[STAGE 2: ANALYST DECISION] Analyst submitted verdict: '{case['analyst_verdict']}'")
        logger.info(f"Analyst rationale: {case['analyst_notes']}")

        # Step 3: Trigger downstream message to end-user and persist feedback loop
        decision_result = orchestrator.process_analyst_decision(
            package_dict=pkg,
            analyst_verdict=case["analyst_verdict"],
            analyst_notes=case["analyst_notes"],
            analyst_id="analyst_yash",
            customer_contact=case["customer_contact"],
            customer_channel=case["customer_channel"],
        )

        print("\n>>> DOWNSTREAM CUSTOMER NOTIFICATION MESSAGE:")
        print(decision_result["user_notification"]["body_text"])
        logger.info(f"[STAGE 3: DECISION COMPLETE] Ground-truth feedback logged for Continuous Retraining Loop.")

    outbox_path = orchestrator.notifier.outbox_file
    feedback_path = orchestrator.feedback_store_path
    logger.info("\n" + "="*70)
    logger.info("ALL SIMULATION CASES PROCESSED SUCCESSFULLY!")
    logger.info("• Notification Outbox Log: %s", outbox_path)
    logger.info("• Continuous Retraining Feedback Store: %s", feedback_path)
    logger.info("="*70)


if __name__ == "__main__":
    main()
