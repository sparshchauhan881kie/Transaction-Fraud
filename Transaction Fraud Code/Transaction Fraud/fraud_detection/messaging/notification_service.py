"""Messaging and notification service for Fraud Analysts and End-Users.

Dispatches live email alerts and notifications via SMTP (e.g. Gmail / AWS SES)
with interactive decision action links and outbox audit logging.
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any
import datetime
import json
import logging
import os
import uuid

from fraud_detection.config import PROCESSED_DIR

logger = logging.getLogger(__name__)


class NotificationChannel(str, Enum):
    EMAIL = "EMAIL"
    PUSH = "PUSH"


class RecipientRole(str, Enum):
    FRAUD_ANALYST = "FRAUD_ANALYST"
    CARDHOLDER_USER = "CARDHOLDER_USER"


@dataclass
class NotificationMessage:
    """Standardized message payload dispatched by the messaging service."""
    message_id: str = field(default_factory=lambda: f"MSG-{uuid.uuid4().hex[:10].upper()}")
    recipient: str = ""
    recipient_role: RecipientRole = RecipientRole.FRAUD_ANALYST
    channel: NotificationChannel = NotificationChannel.EMAIL
    subject: str = ""
    body_text: str = ""
    body_html: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    sent_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    status: str = "DELIVERED"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["recipient_role"] = self.recipient_role.value
        d["channel"] = self.channel.value
        return d


class NotificationService:
    """Notification service supporting live email delivery via SMTP and audit logging."""

    def __init__(
        self,
        outbox_file: Path | str | None = None,
        smtp_host: str | None = None,
        smtp_port: int = 587,
        smtp_user: str | None = None,
        smtp_pass: str | None = None,
    ) -> None:
        self.outbox_file = Path(outbox_file) if outbox_file else (PROCESSED_DIR / "notifications_outbox.jsonl")
        self.outbox_file.parent.mkdir(parents=True, exist_ok=True)
        self.smtp_host = smtp_host or os.getenv("SMTP_HOST")
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user or os.getenv("SMTP_USER")
        self.smtp_pass = smtp_pass or os.getenv("SMTP_PASS")

    def _persist_to_outbox(self, message: NotificationMessage) -> None:
        """Appends the message to the audit outbox store."""
        with open(self.outbox_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(message.to_dict()) + "\n")

    def _send_live_smtp_email(self, recipient: str, subject: str, body_text: str, body_html: str | None = None) -> bool:
        """Dispatches real email over SMTP via smtplib (e.g. Gmail / AWS SES)."""
        import smtplib
        from email.mime.multipart import MIMEMultipart
        from email.mime.text import MIMEText

        if not self.smtp_host or not self.smtp_user or not self.smtp_pass:
            logger.warning("SMTP configuration not fully provided; saved to outbox only.")
            return False

        try:
            msg = MIMEMultipart("alternative")
            msg["From"] = f"Fraud Detection System <{self.smtp_user}>"
            msg["To"] = recipient
            msg["Subject"] = subject

            msg.attach(MIMEText(body_text, "plain", "utf-8"))
            if body_html:
                msg.attach(MIMEText(body_html, "html", "utf-8"))

            logger.info("Connecting to SMTP server %s:%s...", self.smtp_host, self.smtp_port)
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=15) as server:
                server.starttls()
                server.login(self.smtp_user, self.smtp_pass.replace(" ", ""))
                server.sendmail(self.smtp_user, recipient, msg.as_string())

            logger.info("LIVE EMAIL DISPATCHED to %s: '%s'", recipient, subject)
            return True
        except Exception as e:
            logger.error("Failed to send live email via SMTP: %s", str(e))
            return False

    def send_analyst_review_alert(
        self,
        analyst_contact: str,
        package_dict: dict[str, Any],
        channel: NotificationChannel = NotificationChannel.EMAIL,
    ) -> NotificationMessage:
        """Dispatches an interactive alert to the Fraud Analyst requesting investigation approval."""
        pkg_id = package_dict.get("package_id", "UNKNOWN")
        tx_id = package_dict.get("transaction_id", 0)
        amount = package_dict.get("tx_amount", 0.0)
        cust_id = package_dict.get("customer_id", 0)
        term_id = package_dict.get("terminal_id", 0)
        dt = package_dict.get("tx_datetime", "")
        score = package_dict.get("composite_risk_score", 0.0)
        prob = package_dict.get("fraud_probability", 0.0)
        priority = package_dict.get("investigation_priority", "P1_HIGH")
        reasons = package_dict.get("reasons", [])

        reasons_formatted = "\n  • ".join(reasons) if reasons else "No specific rule violations"
        subject = f"🚨 [FRAUD REVIEW REQUEST - {priority}] Transaction #{tx_id} (${amount:,.2f})"

        # Extract multi-model signals
        signals = package_dict.get("model_signals", {})
        s1 = signals.get("model_1_amount", prob * 0.8)
        s2 = signals.get("model_2_terminal", prob * 0.9)
        s3 = signals.get("model_3_velocity", prob * 0.7)
        s4 = signals.get("model_4_ensemble", prob)
        agreement_cnt = package_dict.get("multi_model_agreement_count", 0)

        body_text = (
            f"==========================================================\n"
            f"        FRAUD INVESTIGATION ALERT — HUMAN-AI REVIEW       \n"
            f"==========================================================\n\n"
            f"Review Package ID: {pkg_id}\n"
            f"Transaction ID:    {tx_id}\n"
            f"Timestamp:         {dt}\n"
            f"Transaction Amt:   ${amount:,.2f}\n"
            f"Cardholder ID:     {cust_id}\n"
            f"Merchant Terminal: {term_id}\n\n"
            f"MULTI-MODEL SIGNALS & CONSENSUS:\n"
            f"• Model 1 (Amount Specialist):   {s1*100:.1f}%\n"
            f"• Model 2 (Terminal Specialist): {s2*100:.1f}%\n"
            f"• Model 3 (Velocity Specialist): {s3*100:.1f}%\n"
            f"• Model 4 (Global Ensemble):     {s4*100:.1f}%\n"
            f"• Multi-Model Agreement:         {agreement_cnt} models alerted\n\n"
            f"RISK ASSESSMENT:\n"
            f"• Composite Risk Score: {score} / 100\n"
            f"• Recommended Action:   {package_dict.get('recommended_action', 'REVIEW')}\n"
            f"• Priority:             {priority}\n\n"
            f"TRIGGERED EVIDENCE:\n  • {reasons_formatted}\n\n"
            f"ACTION REQUIRED:\n"
            f"[1] CONFIRM_FRAUD: Hard block transaction and flag card\n"
            f"[2] APPROVE_LEGITIMATE: Mark as false alarm and allow\n"
            f"[3] REQUEST_OTP: Require customer two-factor step-up\n"
            f"=========================================================="
        )

        reasons_html = "".join([f"<li style='margin-bottom: 6px;'>{r}</li>" for r in reasons]) if reasons else "<li>No rule violations</li>"

        # Action button links to local decision webhook server
        base_cb = "http://localhost:8080/decision"
        btn_decline = f"{base_cb}?tx_id={tx_id}&action=CONFIRM_FRAUD&token={pkg_id}"
        btn_approve = f"{base_cb}?tx_id={tx_id}&action=APPROVE_LEGITIMATE&token={pkg_id}"
        btn_otp = f"{base_cb}?tx_id={tx_id}&action=REQUEST_OTP&token={pkg_id}"

        body_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <style>
                body {{ font-family: Arial, sans-serif; background-color: #f4f6f9; margin: 0; padding: 20px; }}
                .container {{ max-width: 600px; margin: auto; background: white; border-radius: 10px; border: 1px solid #e1e8ed; overflow: hidden; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }}
                .header {{ background-color: #d9534f; color: white; padding: 18px 24px; }}
                .content {{ padding: 24px; }}
                .badge {{ background: #fff; color: #d9534f; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }}
                table {{ width: 100%; border-collapse: collapse; margin-bottom: 18px; }}
                td {{ padding: 8px 4px; border-bottom: 1px solid #f0f0f0; }}
                .btn {{ display: inline-block; padding: 12px 20px; border-radius: 6px; text-decoration: none; font-weight: bold; font-size: 14px; text-align: center; margin-right: 8px; margin-bottom: 8px; }}
                .btn-decline {{ background-color: #d9534f; color: white !important; }}
                .btn-approve {{ background-color: #28a745; color: white !important; }}
                .btn-otp {{ background-color: #ffc107; color: #333 !important; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <span class="badge">{priority}</span>
                    <h2 style="margin: 8px 0 0 0;">🚨 Fraud Investigation Alert</h2>
                    <div style="font-size: 13px; opacity: 0.9; margin-top: 4px;">Review Package: {pkg_id}</div>
                </div>
                <div class="content">
                    <table style="font-size: 14px;">
                        <tr><td style="color: #666; width: 40%;">Transaction ID:</td><td><b>#{tx_id}</b></td></tr>
                        <tr><td style="color: #666;">Amount:</td><td><b style="color: #d9534f; font-size: 16px;">${amount:,.2f}</b></td></tr>
                        <tr><td style="color: #666;">Cardholder ID:</td><td>{cust_id}</td></tr>
                        <tr><td style="color: #666;">Merchant Terminal:</td><td>{term_id}</td></tr>
                        <tr><td style="color: #666;">Composite Risk Score:</td><td><b style="color: #d9534f; font-size: 16px;">{score} / 100</b></td></tr>
                    </table>

                    <h4 style="margin: 16px 0 8px 0; color: #333;">Multi-Model Intelligence Signals:</h4>
                    <table style="font-size: 13px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; margin-bottom: 18px;">
                        <tr><td style="padding: 6px 10px;"><b>Model 1 (Amount Specialist):</b></td><td style="padding: 6px 10px; font-weight: bold; color: {'#d9534f' if s1>=0.35 else '#28a745'};">{s1*100:.1f}% {'(ALERT)' if s1>=0.35 else ''}</td></tr>
                        <tr><td style="padding: 6px 10px;"><b>Model 2 (Terminal Specialist):</b></td><td style="padding: 6px 10px; font-weight: bold; color: {'#d9534f' if s2>=0.30 else '#28a745'};">{s2*100:.1f}% {'(ALERT)' if s2>=0.30 else ''}</td></tr>
                        <tr><td style="padding: 6px 10px;"><b>Model 3 (Velocity Specialist):</b></td><td style="padding: 6px 10px; font-weight: bold; color: {'#d9534f' if s3>=0.35 else '#28a745'};">{s3*100:.1f}% {'(ALERT)' if s3>=0.35 else ''}</td></tr>
                        <tr><td style="padding: 6px 10px;"><b>Model 4 (Global Ensemble):</b></td><td style="padding: 6px 10px; font-weight: bold; color: {'#d9534f' if s4>=0.50 else '#28a745'};">{s4*100:.1f}% {'(ALERT)' if s4>=0.50 else ''}</td></tr>
                        <tr style="background: #eef2ff;"><td style="padding: 6px 10px;"><b>Multi-Model Agreement:</b></td><td style="padding: 6px 10px; font-weight: bold; color: #4338ca;">{agreement_cnt} Model(s) Alerted</td></tr>
                    </table>

                    <h4 style="margin: 16px 0 8px 0; color: #333;">Triggered Risk Evidence:</h4>
                    <div style="background: #fff5f5; border-left: 4px solid #d9534f; padding: 12px; border-radius: 4px; font-size: 13px; margin-bottom: 24px;">
                        <ul style="margin: 0; padding-left: 18px; color: #444;">
                            {reasons_html}
                        </ul>
                    </div>

                    <h4 style="margin: 0 0 12px 0; color: #111;">Take Immediate Action (Click Below):</h4>
                    <div style="margin-bottom: 12px;">
                        <a href="{btn_decline}" class="btn btn-decline" target="_blank">🔴 Confirm Fraud & Block</a>
                        <a href="{btn_approve}" class="btn btn-approve" target="_blank">🟢 Approve Legitimate</a>
                        <a href="{btn_otp}" class="btn btn-otp" target="_blank">🟡 Require Step-Up OTP</a>
                    </div>
                    <p style="color: #888; font-size: 12px; margin-top: 14px;">
                        Clicking an option above immediately executes the workflow, notifies the customer, and updates the retraining feedback store.
                    </p>
                </div>
            </div>
        </body>
        </html>
        """

        live_sent = self._send_live_smtp_email(
            recipient=analyst_contact,
            subject=subject,
            body_text=body_text,
            body_html=body_html,
        )

        msg = NotificationMessage(
            recipient=analyst_contact,
            recipient_role=RecipientRole.FRAUD_ANALYST,
            channel=channel,
            subject=subject,
            body_text=body_text,
            body_html=body_html,
            metadata={"package_id": pkg_id, "transaction_id": tx_id, "live_sent": live_sent},
            status="SENT_LIVE" if live_sent else "DELIVERED_LOCAL",
        )
        self._persist_to_outbox(msg)
        logger.info("Dispatched Analyst alert via %s to %s for Txn #%s [Live Sent: %s]",
                    channel.value, analyst_contact, tx_id, live_sent)
        return msg

    def send_customer_decision_notification(
        self,
        customer_contact: str,
        transaction_id: int,
        amount: float,
        final_decision: str,
        channel: NotificationChannel = NotificationChannel.EMAIL,
    ) -> NotificationMessage:
        """Dispatches final decision notice to the cardholder / customer."""
        if final_decision in ("CONFIRM_FRAUD", "AUTO_DECLINE", "DECLINE"):
            subject = "Security Notice: Transaction Declined"
            body_text = (
                f"🔒 Bank Security Alert: Your transaction of ${amount:,.2f} (Txn #{transaction_id}) "
                f"was blocked to protect your account against unauthorized activity. "
                f"If this was you, please contact support or reply to verify."
            )
        elif final_decision in ("APPROVE_LEGITIMATE", "AUTO_APPROVE", "APPROVE"):
            subject = "Transaction Approved"
            body_text = (
                f"✅ Bank Notice: Your transaction of ${amount:,.2f} (Txn #{transaction_id}) "
                f"has been approved and verified. Thank you for your patience."
            )
        elif final_decision in ("REQUEST_OTP", "STEP_UP_CHALLENGE"):
            subject = "Action Required: Verify Transaction"
            body_text = (
                f"📲 Bank Security: Please verify your pending transaction of ${amount:,.2f}. "
                f"Your One-Time Passcode (OTP) is 492-817. Do not share this code with anyone."
            )
        else:
            subject = "Transaction Status Update"
            body_text = f"Notice regarding your transaction #{transaction_id} of ${amount:,.2f}: Status is {final_decision}."

        live_sent = self._send_live_smtp_email(
            recipient=customer_contact,
            subject=subject,
            body_text=body_text,
        )

        msg = NotificationMessage(
            recipient=customer_contact,
            recipient_role=RecipientRole.CARDHOLDER_USER,
            channel=channel,
            subject=subject,
            body_text=body_text,
            metadata={"transaction_id": transaction_id, "final_decision": final_decision, "live_sent": live_sent},
            status="SENT_LIVE" if live_sent else "DELIVERED_LOCAL",
        )
        self._persist_to_outbox(msg)
        logger.info("Dispatched Customer notification via %s to %s for Txn #%s [Decision: %s, Live Sent: %s]",
                    channel.value, customer_contact, transaction_id, final_decision, live_sent)
        return msg
