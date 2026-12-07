"""Alert data structures, categories, severities, and payload schemas."""

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any
import datetime
import uuid


class AlertSeverity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AlertCategory(str, Enum):
    AMOUNT_ANOMALY = "AMOUNT_ANOMALY"
    TERMINAL_RISK = "TERMINAL_RISK"
    VELOCITY_BURST = "VELOCITY_BURST"
    CROSS_RISK = "CROSS_RISK"
    ML_DETECTION = "ML_DETECTION"
    UNUSUAL_CADENCE = "UNUSUAL_CADENCE"
    # Multi-Model alert categories
    MODEL_AMOUNT_ALERT = "MODEL_AMOUNT_ALERT"
    MODEL_TERMINAL_ALERT = "MODEL_TERMINAL_ALERT"
    MODEL_VELOCITY_ALERT = "MODEL_VELOCITY_ALERT"
    MODEL_ENSEMBLE_ALERT = "MODEL_ENSEMBLE_ALERT"


@dataclass
class Alert:
    """Atomic alert emitted by the Detection / Alerts Layer."""
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    alert_name: str = ""
    category: AlertCategory = AlertCategory.AMOUNT_ANOMALY
    severity: AlertSeverity = AlertSeverity.MEDIUM
    transaction_id: int = 0
    customer_id: int = 0
    terminal_id: int = 0
    tx_datetime: str = ""
    tx_amount: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    rule_id: str = ""
    model_source: str = "HEURISTIC_RULE"
    timestamp: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        d["severity"] = self.severity.value
        return d


@dataclass
class AggregatedFeedbackPackage:
    """Unified feedback package produced by the Signal Processing Layer (Alert Aggregator).

    Designed for ingestion by Human-AI Reviewers (HITL) and the Decisioning Engine.
    """
    package_id: str = field(default_factory=lambda: f"AFP-{uuid.uuid4().hex[:12].upper()}")
    transaction_id: int = 0
    tx_datetime: str = ""
    customer_id: int = 0
    terminal_id: int = 0
    tx_amount: float = 0.0

    # Risk summary
    composite_risk_score: float = 0.0  # Normalized 0 to 100
    highest_severity: AlertSeverity = AlertSeverity.LOW
    fraud_probability: float = 0.0     # Output from ML ensemble
    recommended_action: str = "AUTO_APPROVE"

    # Multi-Model Signals & Alerts
    model_signals: dict[str, float] = field(default_factory=dict)
    model_alerts_triggered: list[str] = field(default_factory=list)
    multi_model_agreement_count: int = 0

    # Aggregated alerts
    total_alerts_count: int = 0
    alert_categories_triggered: list[str] = field(default_factory=list)
    atomic_alerts: list[dict[str, Any]] = field(default_factory=list)

    # Correlated Signals & Context
    correlated_signals: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    investigation_priority: str = "P3_LOW"  # P0_CRITICAL, P1_HIGH, P2_MEDIUM, P3_LOW

    # Metadata
    created_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["highest_severity"] = self.highest_severity.value
        return d
