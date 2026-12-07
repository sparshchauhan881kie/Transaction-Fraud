"""Generate comprehensive visual dashboard for the Alerts & Signal Processing Layer."""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
DATA_DIR = str(Path(__file__).resolve().parent / "data" / "processed")
PLOTS_DIR = os.path.join(DATA_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

with open(os.path.join(DATA_DIR, "alerts_summary.json"), "r", encoding="utf-8") as f:
    summary = json.load(f)

# Set styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Alerts & Signal Processing Layer — Evaluation Dashboard", fontsize=18, fontweight='bold', y=0.98)

# 1. Alert Frequency by Category
ax1 = axes[0, 0]
cats = summary["alert_counts_by_category"]
names = list(cats.keys())
counts = list(cats.values())
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
bars1 = ax1.barh(names, counts, color=colors[:len(names)], edgecolor='black', alpha=0.85)
ax1.set_title("1. Atomic Alert Volume by Category", fontsize=13, fontweight='bold')
ax1.set_xlabel("Trigger Count")
for bar in bars1:
    w = bar.get_width()
    ax1.text(w + max(counts)*0.01, bar.get_y() + bar.get_height()/2, f"{int(w):,}",
             va='center', ha='left', fontsize=10, fontweight='bold')
ax1.set_xlim(0, max(counts) * 1.15)

# 2. Alert Severities Distribution
ax2 = axes[0, 1]
sevs = summary["alert_counts_by_severity"]
sev_labels = list(sevs.keys())
sev_counts = list(sevs.values())
sev_colors = {'CRITICAL': '#d62728', 'HIGH': '#ff7f0e', 'MEDIUM': '#f1c40f', 'LOW': '#2ecc71', 'INFO': '#3498db'}
bar_colors = [sev_colors.get(s, '#333333') for s in sev_labels]
wedges, texts, autotexts = ax2.pie(
    sev_counts, labels=sev_labels, autopct='%1.1f%%', colors=bar_colors,
    startangle=140, textprops=dict(fontweight='bold', fontsize=10),
    wedgeprops=dict(edgecolor='black', linewidth=1)
)
ax2.set_title("2. Alert Severity Breakdown", fontsize=13, fontweight='bold')

# 3. Action Routing from Signal Aggregator
ax3 = axes[1, 0]
actions = summary["decision_actions_distribution"]
act_names = list(actions.keys())
act_counts = list(actions.values())
act_colors = {'AUTO_DECLINE': '#e74c3c', 'STEP_UP_CHALLENGE': '#f39c12',
              'HUMAN_ANALYST_REVIEW': '#3498db', 'AUTO_APPROVE': '#2ecc71'}
bar_c = [act_colors.get(a, '#95a5a6') for a in act_names]
bars3 = ax3.bar(act_names, act_counts, color=bar_c, edgecolor='black', alpha=0.85)
ax3.set_title("3. Decision Action Distribution (Aggregated Feedback)", fontsize=13, fontweight='bold')
ax3.set_ylabel("Transaction Count")
ax3.set_yscale('log')
for bar in bars3:
    h = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, h * 1.15, f"{int(h):,}",
             ha='center', va='bottom', fontsize=10, fontweight='bold')
ax3.set_ylim(1, max(act_counts) * 5)
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=15)

# 4. Multi-Signal Compression & Composite Score Metrics
ax4 = axes[1, 1]
ax4.axis('off')

comp = summary["composite_scores"]
tot_tx = summary["total_transactions_evaluated"]
tot_alerts = summary["total_atomic_alerts_emitted"]
tx_with_alerts = summary["transactions_triggering_alerts"]
multi_alert = summary["multi_alert_correlated_transactions"]
compression = summary["alert_compression_factor"]

card_text = (
    f"ALERT AGGREGATION & SIGNAL FUSION METRICS\n"
    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
    f"• Total Transactions Evaluated:       {tot_tx:,}\n"
    f"• Total Atomic Alerts Emitted:         {tot_alerts:,}\n"
    f"• Transactions with ≥1 Alert:          {tx_with_alerts:,} ({tx_with_alerts/tot_tx*100:.2f}%)\n"
    f"• Multi-Alert Correlated Events:       {multi_alert:,}\n"
    f"• Alert Compression Factor:            {compression:.2f}x\n"
    f"  (Consolidates multiple alerts into 1 unified package)\n\n"
    f"COMPOSITE RISK SCORING (Scale 0 - 100):\n"
    f"• Mean Composite Score (Fraud):        {comp['fraud_mean']} / 100\n"
    f"• Median Composite Score (Fraud):      {comp['fraud_median']} / 100\n"
    f"• Mean Composite Score (Legit):        {comp['legit_mean']} / 100\n"
    f"• Median Composite Score (Legit):      {comp['legit_median']} / 100\n\n"
    f"KEY SYSTEM VALUE:\n"
    f"✓ Eliminates alert fatigue for fraud analysts\n"
    f"✓ Fuses ML probabilities with rule-based evidence\n"
    f"✓ Structured payload for Human-in-the-Loop (HITL) review"
)

ax4.text(0.05, 0.95, card_text, transform=ax4.transAxes,
         fontsize=11, fontfamily='monospace', va='top',
         bbox=dict(boxstyle='round,pad=0.8', facecolor='#f8f9fa', edgecolor='#bdc3c7', linewidth=1.5))

plt.tight_layout()
out_path = os.path.join(PLOTS_DIR, "alert_signal_processing_dashboard.png")
plt.savefig(out_path, dpi=300)
import sys
sys.stdout.reconfigure(encoding="utf-8")
print(f"Dashboard plot saved to: {out_path}")
