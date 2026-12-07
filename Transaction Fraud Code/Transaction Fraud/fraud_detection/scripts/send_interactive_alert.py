"""Dispatch an interactive email alert with clickable decision action buttons to the configured analyst inbox."""

import json
import os
from pathlib import Path
from fraud_detection.hitl.hitl_engine import HITLWorkflowOrchestrator
from fraud_detection.messaging.notification_service import (
    NotificationService,
    NotificationChannel,
)

GMAIL_USER = os.getenv("SMTP_USER", "analyst@example.com")
GMAIL_APP_PASS = os.getenv("SMTP_PASS", "")

# Initialize notification service with live Gmail credentials
notifier = NotificationService(
    smtp_host="smtp.gmail.com",
    smtp_port=587,
    smtp_user=GMAIL_USER,
    smtp_pass=GMAIL_APP_PASS,
)

orchestrator = HITLWorkflowOrchestrator(notification_service=notifier)

# Load sample feedback package
from fraud_detection.config import PROCESSED_DIR
pkg_file = PROCESSED_DIR / "sample_feedback_packages.json"
with open(pkg_file, "r", encoding="utf-8") as f:
    packages = json.load(f)

# Pick suspicious transaction package
pkg = packages[1]
tx_id = pkg["transaction_id"]
amount = pkg["tx_amount"]

print(f"Sending Interactive Actionable Email Alert for Txn #{tx_id} (${amount:,.2f}) to {GMAIL_USER}...")

res = orchestrator.trigger_investigation(
    package_dict=pkg,
    analyst_contact=GMAIL_USER,
    channel=NotificationChannel.EMAIL,
)

print(f"Result Status: {res['status']}")
print(f"Live Sent: {res['notification_sent']['metadata'].get('live_sent')}")
print("Check your email and click any action button to test real-time approval!")
