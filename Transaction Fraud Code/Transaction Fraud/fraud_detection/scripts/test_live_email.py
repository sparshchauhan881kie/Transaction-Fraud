"""Send a live test alert to the configured analyst inbox over live SMTP."""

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

# Configure live SMTP notification service
notifier = NotificationService(
    smtp_host="smtp.gmail.com",
    smtp_port=587,
    smtp_user=GMAIL_USER,
    smtp_pass=GMAIL_APP_PASS,
)

orchestrator = HITLWorkflowOrchestrator(notification_service=notifier)

from fraud_detection.config import PROCESSED_DIR
sample_pkg_file = PROCESSED_DIR / "sample_feedback_packages.json"
with open(sample_pkg_file, "r", encoding="utf-8") as f:
    packages = json.load(f)

# Pick an interesting high-risk package
pkg = packages[0]
print(f"Dispatched live test alert for Txn #{pkg['transaction_id']} to {GMAIL_USER}...")

res = orchestrator.trigger_investigation(
    package_dict=pkg,
    analyst_contact=GMAIL_USER,
    channel=NotificationChannel.EMAIL,
)

print(f"Result Status: {res['status']}")
print(f"Live Sent: {res['notification_sent']['metadata'].get('live_sent')}")
