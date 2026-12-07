"""Package initializer for fraud_detection.messaging."""

from fraud_detection.messaging.notification_service import (
    NotificationChannel,
    RecipientRole,
    NotificationMessage,
    NotificationService,
)

__all__ = [
    "NotificationChannel",
    "RecipientRole",
    "NotificationMessage",
    "NotificationService",
]
