"""Test live SMS dispatch over SMTP gateways."""

import logging
import os
from fraud_detection.messaging.notification_service import (
    NotificationService,
    NotificationChannel,
)

logging.basicConfig(level=logging.INFO)

notifier = NotificationService(
    smtp_host="smtp.gmail.com",
    smtp_port=587,
    smtp_user=os.getenv("SMTP_USER", "analyst@example.com"),
    smtp_pass=os.getenv("SMTP_PASS", ""),
)

PHONE_NUMBER = os.getenv("TEST_PHONE_NUMBER", "+1-555-0100")
print(f"Sending live SMS fraud alert to {PHONE_NUMBER} via SMTP gateway...")

msg = notifier.send_customer_decision_notification(
    customer_contact=PHONE_NUMBER,
    transaction_id=1491647,
    amount=221.26,
    final_decision="CONFIRM_FRAUD",
    channel=NotificationChannel.SMS,
)

print(f"Delivery Status: {msg.status}")
print(f"Live Dispatched: {msg.metadata.get('live_sent')}")
print("Check your phone for the incoming text message!")
