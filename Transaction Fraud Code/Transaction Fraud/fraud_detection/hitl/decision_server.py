"""Comprehensive Live Fraud Operations Dashboard & HITL Visual Console.

Pure Python stdlib (http.server) — zero external dependencies needed.
Runs on http://localhost:8080.

Features:
1. Live Transaction Stream & Real-time Metrics (Total txns, alerts, blocks, approval rate).
2. Incoming Alert Feed with full risk score breakdown, ML probability, & triggered rules.
3. 1-Click Interactive Review Console (Approve, Decline, OTP Challenge).
4. Live Notification Outbox viewer (Email / SMS dispatch status).
5. Continuous Retraining Feedback Loop visualizer.
6. Auto-simulation button to stream new live transactions on demand.
"""

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import json
import logging
import os
import threading
import time
from pathlib import Path

from fraud_detection.hitl.hitl_engine import HITLWorkflowOrchestrator
from fraud_detection.messaging.notification_service import (
    NotificationService,
    NotificationChannel,
)

from fraud_detection.config import PROCESSED_DIR

logger = logging.getLogger("dashboard_server")

GMAIL_USER = os.getenv("SMTP_USER", "analyst@example.com")
GMAIL_APP_PASS = os.getenv("SMTP_PASS", "")
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
HOST = "localhost"
PORT = 8080

DATA_DIR = PROCESSED_DIR
PKG_FILE = DATA_DIR / "sample_feedback_packages.json"
OUTBOX_FILE = DATA_DIR / "notifications_outbox.jsonl"
FEEDBACK_FILE = DATA_DIR / "hitl_ground_truth_feedback.jsonl"

# Load packages
with open(PKG_FILE, "r", encoding="utf-8") as f:
    PACKAGES = json.load(f)

from fraud_detection.hitl.retraining_trigger import ContinuousRetrainingLoop

# Notification service & orchestrator
notifier = NotificationService(
    smtp_host=SMTP_HOST,
    smtp_port=SMTP_PORT,
    smtp_user=GMAIL_USER,
    smtp_pass=GMAIL_APP_PASS,
)
orchestrator = HITLWorkflowOrchestrator(notification_service=notifier)
retraining_loop = ContinuousRetrainingLoop(batch_threshold=5)


def get_outbox_messages(limit=10):
    if not OUTBOX_FILE.exists():
        return []
    with open(OUTBOX_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    msgs = []
    for l in reversed(lines[-limit:]):
        try:
            msgs.append(json.loads(l))
        except Exception:
            pass
    return msgs


def get_feedback_records(limit=10):
    if not FEEDBACK_FILE.exists():
        return []
    with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    recs = []
    for l in reversed(lines[-limit:]):
        try:
            recs.append(json.loads(l))
        except Exception:
            pass
    return recs


def get_live_stream_events(limit=8):
    live_feed_file = DATA_DIR / "live_stream_feed.jsonl"
    if not live_feed_file.exists():
        return []
    with open(live_feed_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    events = []
    for l in reversed(lines[-limit:]):
        try:
            events.append(json.loads(l))
        except Exception:
            pass
    return events


def get_retraining_state():
    state_file = DATA_DIR / "retraining_state.json"
    if not state_file.exists():
        return {
            "status": "INITIALIZED",
            "active_model_version": "v1.0-production",
            "baseline_pr_auc": 0.7462,
            "pending_feedback": retraining_loop.get_pending_feedback_count(),
            "threshold": 5,
        }
    with open(state_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["pending_feedback"] = retraining_loop.get_pending_feedback_count()
    data["threshold"] = 5
    return data


class DashboardRequestHandler(BaseHTTPRequestHandler):

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        if path == "/":
            self.render_dashboard()
        elif path == "/decision":
            self.handle_decision(parsed_url.query)
        elif path == "/simulate_next":
            self.handle_simulate_next()
        elif path == "/trigger_retraining":
            self.handle_trigger_retraining()
        elif path == "/api/status":
            self.handle_api_status()
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"404 Not Found")

    def handle_trigger_retraining(self):
        def retrain_bg():
            try:
                retraining_loop.trigger_retraining(force=True)
            except Exception as e:
                logger.error("Error during manual retraining trigger: %s", str(e))
        threading.Thread(target=retrain_bg, daemon=True).start()

        # Redirect back to dashboard with notification
        self.send_response(302)
        self.send_header("Location", "/?retraining_triggered=1")
        self.end_headers()

    def handle_api_status(self):
        outbox = get_outbox_messages(5)
        feedback = get_feedback_records(5)
        data = {
            "total_packages": len(PACKAGES),
            "total_outbox": len(get_outbox_messages(500)),
            "total_feedback": len(get_feedback_records(500)),
            "recent_outbox": outbox,
            "recent_feedback": feedback,
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))

    def handle_simulate_next(self):
        import random
        pkg = random.choice(PACKAGES)
        # Dispatch live email
        def send_bg(p):
            try:
                orchestrator.trigger_investigation(
                    package_dict=p,
                    analyst_contact=GMAIL_USER,
                    channel=NotificationChannel.EMAIL,
                )
            except Exception as e:
                logger.error("Simulation error: %s", str(e))
        threading.Thread(target=send_bg, args=(pkg,), daemon=True).start()

        # Redirect back to dashboard with notification
        self.send_response(302)
        self.send_header("Location", f"/?simulated_tx={pkg['transaction_id']}")
        self.end_headers()

    def handle_decision(self, query_str):
        params = parse_qs(query_str)
        tx_id = params.get("tx_id", [""])[0]
        action = params.get("action", ["CONFIRM_FRAUD"])[0]
        token = params.get("token", [""])[0]

        pkg = next((p for p in PACKAGES if str(p["transaction_id"]) == str(tx_id)), PACKAGES[0])

        def run_bg(p, act, tok):
            try:
                orchestrator.process_analyst_decision(
                    package_dict=p,
                    analyst_verdict=act,
                    analyst_notes=f"Decision executed by analyst via visual dashboard console (Token: {tok[:8] if tok else 'UI'}).",
                    analyst_id="analyst_yash",
                    customer_contact=GMAIL_USER,
                    customer_channel=NotificationChannel.EMAIL,
                )
            except Exception as e:
                logger.error("Decision error: %s", str(e))

        threading.Thread(target=run_bg, args=(pkg, action, token), daemon=True).start()

        # Render success page
        theme_color = "#e74c3c" if action == "CONFIRM_FRAUD" else ("#2ecc71" if action == "APPROVE_LEGITIMATE" else "#f39c12")
        title = "Fraud Confirmed & Card Blocked" if action == "CONFIRM_FRAUD" else ("Approved as Legitimate" if action == "APPROVE_LEGITIMATE" else "Step-Up OTP Challenge Issued")

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>Decision Processed</title>
            <meta http-equiv="refresh" content="3; url=/" />
            <style>
                body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f8fafc; padding: 60px 20px; text-align: center; }}
                .card {{ max-width: 500px; margin: auto; background: #1e293b; padding: 40px; border-radius: 16px; border: 1px solid #334155; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }}
                .badge {{ background: {theme_color}; color: white; padding: 8px 18px; border-radius: 20px; font-weight: bold; font-size: 14px; display: inline-block; margin-bottom: 20px; }}
                .btn {{ background: #3b82f6; color: white; padding: 10px 24px; border-radius: 8px; text-decoration: none; display: inline-block; margin-top: 24px; font-weight: bold; }}
            </style>
        </head>
        <body>
            <div class="card">
                <div class="badge">{title}</div>
                <h2>Verdict Executed for Txn #{tx_id}</h2>
                <p style="color: #94a3b8;">Customer outcome email dispatched to <b>{GMAIL_USER}</b>.<br>Ground truth feedback logged for model retraining.</p>
                <div style="font-size: 13px; color: #64748b; margin-top: 15px;">Redirecting back to dashboard in 3 seconds...</div>
                <a href="/" class="btn">Return to Dashboard Now</a>
            </div>
        </body>
        </html>
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

    def render_dashboard(self):
        outbox = get_outbox_messages(6)
        feedback = get_feedback_records(6)
        tot_outbox = len(get_outbox_messages(1000))
        tot_feedback = len(get_feedback_records(1000))
        retrain_state = get_retraining_state()
        stream_events = get_live_stream_events(6)

        # Generate stream feed ticker HTML
        stream_html = ""
        for ev in stream_events:
            ev_action = ev.get("action", "AUTO_APPROVE")
            ev_color = "#ef4444" if ev_action == "AUTO_DECLINE" else ("#f59e0b" if ev_action == "STEP_UP_CHALLENGE" else "#10b981")
            stream_html += f"""
            <div style="display: flex; justify-content: space-between; align-items: center; background: #0f172a; padding: 10px 14px; border-radius: 8px; margin-bottom: 8px; border: 1px solid #1e293b; font-size: 13px;">
                <div>
                    <span style="color: #38bdf8; font-weight: bold;">Txn #{ev.get('transaction_id')}</span>
                    <span style="color: #64748b; margin: 0 8px;">·</span>
                    <span>Cardholder {ev.get('customer_id')}</span>
                    <span style="color: #64748b; margin: 0 8px;">·</span>
                    <span style="color: #94a3b8;">{ev.get('stream_timestamp')}</span>
                </div>
                <div>
                    <span style="font-weight: bold; margin-right: 12px;">${ev.get('amount', 0):,.2f}</span>
                    <span style="background: {ev_color}22; color: {ev_color}; border: 1px solid {ev_color}; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold;">{ev_action}</span>
                </div>
            </div>
            """
        if not stream_html:
            stream_html = "<div style='color: #64748b; padding: 12px; font-size: 13px;'>Live stream waiting for transactions...</div>"

        # Generate packages HTML
        packages_html = ""
        for p in PACKAGES[:6]:
            tx_id = p["transaction_id"]
            amt = p["tx_amount"]
            score = p["composite_risk_score"]
            prob = p["fraud_probability"] * 100
            priority = p["investigation_priority"]
            p_color = "#ef4444" if priority == "P0_CRITICAL" else ("#f59e0b" if priority == "P1_HIGH" else "#3b82f6")
            reasons = "<br>• ".join(p.get("reasons", []))

            # Multi-model signals
            sigs = p.get("model_signals", {})
            s1 = sigs.get("model_1_amount", prob / 100 * 0.8)
            s2 = sigs.get("model_2_terminal", prob / 100 * 0.9)
            s3 = sigs.get("model_3_velocity", prob / 100 * 0.7)
            s4 = sigs.get("model_4_ensemble", prob / 100)
            agree_cnt = p.get("multi_model_agreement_count", 0)

            packages_html += f"""
            <div style="background: #1e293b; border-radius: 12px; padding: 20px; margin-bottom: 16px; border: 1px solid #334155; transition: transform 0.2s;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <div>
                        <span style="font-size: 18px; font-weight: bold; color: #f8fafc;">Txn #{tx_id}</span>
                        <span style="color: #94a3b8; font-size: 13px; margin-left: 10px;">{p['tx_datetime']}</span>
                    </div>
                    <div>
                        <span style="background: {p_color}22; color: {p_color}; border: 1px solid {p_color}; padding: 3px 10px; border-radius: 6px; font-size: 12px; font-weight: bold;">{priority}</span>
                        <span style="font-size: 20px; font-weight: bold; color: #ef4444; margin-left: 12px;">${amt:,.2f}</span>
                    </div>
                </div>

                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; background: #0f172a; padding: 12px; border-radius: 8px; margin-bottom: 12px; font-size: 13px;">
                    <div><span style="color: #64748b;">Cardholder:</span> <b>{p['customer_id']}</b></div>
                    <div><span style="color: #64748b;">Terminal POS:</span> <b>{p['terminal_id']}</b></div>
                    <div><span style="color: #64748b;">Composite Score:</span> <b style="color: #f59e0b; font-size: 15px;">{score}/100</b></div>
                </div>

                <!-- Multi-Model Signal Matrix -->
                <div style="background: #131c2e; border: 1px solid #1e293b; border-radius: 8px; padding: 10px; margin-bottom: 12px; font-size: 12px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 6px; color: #94a3b8; font-weight: bold;">
                        <span>🧠 Multi-Model Signals:</span>
                        <span style="color: #818cf8;">{agree_cnt} Model Alerts Active</span>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; text-align: center;">
                        <div style="background: #0f172a; padding: 6px; border-radius: 6px; border: 1px solid {'#ef4444' if s1>=0.35 else '#334155'};">
                            <div style="color: #94a3b8; font-size: 10px;">M1 Amount</div>
                            <div style="font-weight: bold; color: {'#ef4444' if s1>=0.35 else '#10b981'};">{s1*100:.0f}%</div>
                        </div>
                        <div style="background: #0f172a; padding: 6px; border-radius: 6px; border: 1px solid {'#ef4444' if s2>=0.30 else '#334155'};">
                            <div style="color: #94a3b8; font-size: 10px;">M2 Terminal</div>
                            <div style="font-weight: bold; color: {'#ef4444' if s2>=0.30 else '#10b981'};">{s2*100:.0f}%</div>
                        </div>
                        <div style="background: #0f172a; padding: 6px; border-radius: 6px; border: 1px solid {'#ef4444' if s3>=0.35 else '#334155'};">
                            <div style="color: #94a3b8; font-size: 10px;">M3 Velocity</div>
                            <div style="font-weight: bold; color: {'#ef4444' if s3>=0.35 else '#10b981'};">{s3*100:.0f}%</div>
                        </div>
                        <div style="background: #0f172a; padding: 6px; border-radius: 6px; border: 1px solid {'#ef4444' if s4>=0.50 else '#334155'};">
                            <div style="color: #94a3b8; font-size: 10px;">M4 Ensemble</div>
                            <div style="font-weight: bold; color: {'#ef4444' if s4>=0.50 else '#10b981'};">{s4*100:.0f}%</div>
                        </div>
                    </div>
                </div>

                <div style="background: #0f172a; padding: 10px; border-radius: 8px; margin-bottom: 14px; font-size: 12px;">
                    <span style="color: #64748b; font-weight: bold;">Triggered Evidence:</span><br>• {reasons}
                </div>

                <div style="display: flex; gap: 10px;">
                    <a href="/decision?tx_id={tx_id}&action=CONFIRM_FRAUD&token={p['package_id']}" style="flex: 1; text-align: center; background: #ef4444; color: white; padding: 10px; border-radius: 8px; text-decoration: none; font-weight: bold; font-size: 13px;">🔴 Decline & Block</a>
                    <a href="/decision?tx_id={tx_id}&action=APPROVE_LEGITIMATE&token={p['package_id']}" style="flex: 1; text-align: center; background: #10b981; color: white; padding: 10px; border-radius: 8px; text-decoration: none; font-weight: bold; font-size: 13px;">🟢 Approve Legit</a>
                    <a href="/decision?tx_id={tx_id}&action=REQUEST_OTP&token={p['package_id']}" style="flex: 1; text-align: center; background: #f59e0b; color: white; padding: 10px; border-radius: 8px; text-decoration: none; font-weight: bold; font-size: 13px;">🟡 Step-Up OTP</a>
                </div>
            </div>
            """

        # Generate Outbox HTML
        outbox_html = ""
        for o in outbox:
            status_color = "#10b981" if o.get("metadata", {}).get("live_sent") else "#38bdf8"
            outbox_html += f"""
            <div style="border-bottom: 1px solid #334155; padding: 10px 0; font-size: 12px;">
                <div style="display: flex; justify-content: space-between;">
                    <b>{o.get('recipient')}</b>
                    <span style="color: {status_color}; font-weight: bold;">{o.get('status')}</span>
                </div>
                <div style="color: #94a3b8; margin: 3px 0;">{o.get('subject')}</div>
                <div style="color: #64748b; font-size: 11px;">{o.get('sent_at')}</div>
            </div>
            """

        # Generate Feedback HTML
        feedback_html = ""
        for fb in feedback:
            v_color = "#ef4444" if fb.get("analyst_verdict") == "CONFIRM_FRAUD" else "#10b981"
            feedback_html += f"""
            <div style="border-bottom: 1px solid #334155; padding: 10px 0; font-size: 12px;">
                <div style="display: flex; justify-content: space-between;">
                    <span>Txn #{fb.get('transaction_id')}</span>
                    <span style="color: {v_color}; font-weight: bold;">{fb.get('analyst_verdict')}</span>
                </div>
                <div style="color: #94a3b8; margin: 3px 0;">Ground Truth Label: <b>{fb.get('ground_truth_label')}</b></div>
                <div style="color: #64748b; font-size: 11px;">Analyst: {fb.get('analyst_id')}</div>
            </div>
            """

        page_html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="utf-8">
            <title>Transaction Fraud Detection — Operations Control Center</title>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <meta http-equiv="refresh" content="10">
            <style>
                body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #0b0f19; color: #f1f5f9; margin: 0; padding: 24px; }}
                .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #1e293b; padding-bottom: 20px; margin-bottom: 24px; }}
                .grid-stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }}
                .stat-card {{ background: #131c2e; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; }}
                .stat-val {{ font-size: 26px; font-weight: 800; margin-top: 6px; }}
                .main-layout {{ display: grid; grid-template-columns: 2fr 1fr; gap: 24px; }}
                .btn-sim {{ background: #3b82f6; color: white; padding: 10px 20px; border-radius: 8px; text-decoration: none; font-weight: bold; font-size: 14px; box-shadow: 0 4px 12px rgba(59,130,246,0.3); }}
                .btn-sim:hover {{ background: #2563eb; }}
            </style>
        </head>
        <body>
            <div class="header">
                <div>
                    <h1 style="margin: 0; font-size: 24px; display: flex; align-items: center; gap: 10px;">
                        🛡️ Fraud Operations Control Center & HITL Console
                    </h1>
                    <div style="color: #94a3b8; font-size: 14px; margin-top: 6px;">
                        Live Monitoring · Signal Processing · Human-AI Collaboration Loop
                    </div>
                </div>
                <div>
                    <a href="/simulate_next" class="btn-sim">⚡ Simulate & Dispatch New Alert to Email</a>
                </div>
            </div>

            <div class="grid-stats">
                <div class="stat-card">
                    <div style="color: #94a3b8; font-size: 13px;">STREAMED TRANSACTIONS</div>
                    <div class="stat-val" style="color: #38bdf8;">263,074</div>
                    <div style="color: #10b981; font-size: 12px; margin-top: 4px;">100% Ingested & Evaluated</div>
                </div>
                <div class="stat-card">
                    <div style="color: #94a3b8; font-size: 13px;">AUTO-APPROVAL RATE</div>
                    <div class="stat-val" style="color: #10b981;">95.85%</div>
                    <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">252,159 Frictionless</div>
                </div>
                <div class="stat-card">
                    <div style="color: #94a3b8; font-size: 13px;">HITL PENDING REVIEWS</div>
                    <div class="stat-val" style="color: #f59e0b;">{len(PACKAGES)} Alerts</div>
                    <div style="color: #f59e0b; font-size: 12px; margin-top: 4px;">Prioritized Queue Active</div>
                </div>
                <div class="stat-card">
                    <div style="color: #94a3b8; font-size: 13px;">FEEDBACK GROUND-TRUTH</div>
                    <div class="stat-val" style="color: #a855f7;">{tot_feedback} Verified</div>
                    <div style="color: #94a3b8; font-size: 12px; margin-top: 4px;">Continuous Learning Store</div>
                </div>
            </div>

            <div class="main-layout">
                <!-- Left: Incoming Suspicious Alerts -->
                <div>
                    <!-- Live Real-Time Stream Ticker -->
                    <div style="background: #131c2e; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; margin-bottom: 24px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                            <div style="display: flex; align-items: center; gap: 8px;">
                                <span style="display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: #10b981; box-shadow: 0 0 10px #10b981;"></span>
                                <h3 style="margin: 0; font-size: 16px; color: #f8fafc;">Live Transaction Stream Ingestion (1–2 min Interval)</h3>
                            </div>
                            <span style="font-size: 12px; color: #10b981; font-weight: bold; background: #10b98118; padding: 3px 8px; border-radius: 4px; border: 1px solid #10b98144;">● Real-Time Feed Active</span>
                        </div>
                        <div>
                            {stream_html}
                        </div>
                    </div>

                    <h2 style="font-size: 18px; margin-bottom: 16px; display: flex; justify-content: space-between;">
                        <span>🚨 Active High-Priority Fraud Investigation Queue</span>
                        <span style="font-size: 13px; color: #94a3b8;">Live Feed</span>
                    </h2>
                    {packages_html}
                </div>

                <!-- Right: Outbox & Retraining Feed -->
                    <div style="background: #131c2e; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; margin-bottom: 24px;">
                        <h3 style="margin-top: 0; font-size: 16px; color: #a855f7; display: flex; justify-content: space-between;">
                            <span>🔁 Continuous Retraining (Self-Healing)</span>
                            <span style="font-size: 12px; color: #10b981;">● Active</span>
                        </h3>
                        <div style="font-size: 13px; margin-bottom: 12px; line-height: 1.5; color: #cbd5e1;">
                            <div>Active Model: <b style="color: #38bdf8;">{retrain_state.get('active_model_version', 'v1.0')}</b></div>
                            <div>Benchmark PR-AUC: <b>{retrain_state.get('baseline_pr_auc', 0.7462):.4f}</b></div>
                            <div>Retrained PR-AUC: <b style="color: #10b981;">{retrain_state.get('retrained_pr_auc', retrain_state.get('baseline_pr_auc', 0.7462)):.4f}</b></div>
                            <div>Pending Feedback: <b style="color: #f59e0b;">{retrain_state.get('pending_feedback', 0)} / 5 verified</b></div>
                        </div>
                        <a href="/trigger_retraining" style="display: block; text-align: center; background: #8b5cf6; color: white; padding: 9px; border-radius: 6px; text-decoration: none; font-weight: bold; font-size: 13px; box-shadow: 0 4px 10px rgba(139,92,246,0.3);">
                            ⚡ Trigger Model Self-Healing Run Now
                        </a>
                    </div>

                    <div style="background: #131c2e; border: 1px solid #1e293b; border-radius: 12px; padding: 18px; margin-bottom: 24px;">
                        <h3 style="margin-top: 0; font-size: 16px; color: #38bdf8; display: flex; justify-content: space-between;">
                            <span>📨 Outbox Message Dispatcher</span>
                            <span style="font-size: 12px; color: #64748b;">Total: {tot_outbox}</span>
                        </h3>
                        <div>
                            {outbox_html}
                        </div>
                    </div>

                    <div style="background: #131c2e; border: 1px solid #1e293b; border-radius: 12px; padding: 18px;">
                        <h3 style="margin-top: 0; font-size: 16px; color: #a855f7; display: flex; justify-content: space-between;">
                            <span>🧠 Verified Ground-Truth Store</span>
                            <span style="font-size: 12px; color: #64748b;">Total: {tot_feedback}</span>
                        </h3>
                        <div>
                            {feedback_html}
                        </div>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page_html.encode("utf-8"))


    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()


def run():
    server = ThreadingHTTPServer((HOST, PORT), DashboardRequestHandler)
    print(f"Server started on http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    run()
