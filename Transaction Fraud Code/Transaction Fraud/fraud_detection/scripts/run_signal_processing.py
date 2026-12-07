"""Pipeline execution script: Runs Detection Rules/ML Alerting & Signal Processing Layer

Iterates across test set transactions, generates atomic alerts, fuses them via
SignalProcessingAggregator, and outputs summary analytics and sample packages.
"""

from pathlib import Path
import json
import logging
import sys
import time
from collections import Counter
import numpy as np
import polars as pl

from fraud_detection.config import load_config
from fraud_detection.alerts.alert_engine import AlertEngine
from fraud_detection.signal_processing.aggregator import SignalProcessingAggregator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("signal_processing_pipeline")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    logger.info("Initializing Alerts & Signal Processing Pipeline...")

    config = load_config()
    processed_dir = Path(config["data"]["processed_dir"])

    # Load test dataset
    logger.info("Loading test partition from %s...", processed_dir)
    test_df = pl.read_parquet(processed_dir / "fraud_features_test.parquet")
    logger.info("Test dataset loaded: %d rows", len(test_df))

    # Load feature catalog
    with open(processed_dir / "feature_columns.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    feature_cols = catalog["feature_columns"]

    from fraud_detection.models.multi_model_system import MultiModelFraudSystem

    model_system_path = processed_dir / "multi_model_system.pkl"
    train_df = pl.read_parquet(processed_dir / "fraud_features_train.parquet")
    val_df = pl.read_parquet(processed_dir / "fraud_features_validation.parquet")

    X_train = train_df.select(feature_cols).to_pandas()
    y_train = train_df["TX_FRAUD"].to_numpy()
    X_val = val_df.select(feature_cols).to_pandas()
    y_val = val_df["TX_FRAUD"].to_numpy()
    X_test = test_df.select(feature_cols).to_pandas()
    y_test = test_df["TX_FRAUD"].to_numpy()

    if model_system_path.exists():
        logger.info("Loading pre-trained MultiModelFraudSystem from %s...", model_system_path)
        multi_system = MultiModelFraudSystem.load(model_system_path)
    else:
        n_neg = int(np.sum(y_train == 0))
        n_pos = int(np.sum(y_train == 1))
        scale_pos_weight = float(n_neg / n_pos)

        logger.info("Training MultiModelFraudSystem (4 specialized domain models)...")
        multi_system = MultiModelFraudSystem(
            scale_pos_weight=scale_pos_weight,
            random_state=42,
        )
        multi_system.fit(X_train, y_train, X_val, y_val, all_features=feature_cols, early_stopping_rounds=25)
        multi_system.save(model_system_path)

    logger.info("Generating batch signals across test partition (4 models)...")
    test_signals = multi_system.predict_signals(X_test)
    logger.info("Test signals computed: M1(Amount), M2(Terminal), M3(Velocity), M4(Global Ensemble).")

    # Initialize Alert Engine and Signal Aggregator
    alert_engine = AlertEngine(
        high_amount_threshold=220.0,
        amount_median_multiplier=4.0,
        terminal_risk_threshold=0.05,
        velocity_ratio_threshold=3.0,
        model_thresholds=multi_system.thresholds,
    )
    aggregator = SignalProcessingAggregator(
        ml_score_weight=0.60,
        rule_score_weight=0.40,
        auto_decline_score=70.0,
        challenge_score=40.0,
    )

    # Columns needed for rule evaluation
    eval_cols = [
        "TRANSACTION_ID", "CUSTOMER_ID", "TERMINAL_ID", "TX_DATETIME", "tx_amount",
        "amount_vs_customer_median", "terminal_fraud_risk_7d_lag7", "terminal_fraud_count_14d_lag7",
        "customer_velocity_acceleration", "customer_velocity_ratio", "new_customer_on_risky_terminal",
        "TX_FRAUD", "TX_FRAUD_SCENARIO",
    ]
    eval_df = test_df.select(eval_cols).to_pandas()

    total_alerts_emitted = 0
    alert_name_counts: Counter[str] = Counter()
    alert_category_counts: Counter[str] = Counter()
    alert_severity_counts: Counter[str] = Counter()

    transactions_with_alerts = 0
    multi_alert_transactions = 0
    action_counts: Counter[str] = Counter()
    priority_counts: Counter[str] = Counter()

    composite_scores_fraud = []
    composite_scores_legit = []

    sample_packages = []
    alert_co_occurrences: dict[str, Counter[str]] = {}

    s1_all = test_signals["model_1_amount"]
    s2_all = test_signals["model_2_terminal"]
    s3_all = test_signals["model_3_velocity"]
    s4_all = test_signals["model_4_ensemble"]

    logger.info("Processing signals and multi-alert correlation across %d transactions...", len(eval_df))
    for idx, row in eval_df.iterrows():
        signals_i = {
            "model_1_amount": float(s1_all[idx]),
            "model_2_terminal": float(s2_all[idx]),
            "model_3_velocity": float(s3_all[idx]),
            "model_4_ensemble": float(s4_all[idx]),
        }
        is_fraud = bool(row["TX_FRAUD"] == 1)

        # 1. Alert Layer (Atomic Rules + Dedicated Model Alerts)
        alerts = alert_engine.evaluate_transaction(
            row=row.to_dict(),
            fraud_prob=signals_i["model_4_ensemble"],
            model_signals=signals_i,
        )

        if alerts:
            transactions_with_alerts += 1
            total_alerts_emitted += len(alerts)
            if len(alerts) > 1:
                multi_alert_transactions += 1

            for a in alerts:
                alert_name_counts[a.alert_name] += 1
                alert_category_counts[a.category.value] += 1
                alert_severity_counts[a.severity.value] += 1

            # Co-occurrence tracking
            names = [a.alert_name for a in alerts]
            for n1 in names:
                if n1 not in alert_co_occurrences:
                    alert_co_occurrences[n1] = Counter()
                for n2 in names:
                    if n1 != n2:
                        alert_co_occurrences[n1][n2] += 1

        # 2. Signal Processing Layer (Alert Aggregator & Multi-Model Fusion)
        feedback_pkg = aggregator.aggregate_transaction_signals(
            transaction_id=int(row["TRANSACTION_ID"]),
            tx_datetime=str(row["TX_DATETIME"]),
            customer_id=int(row["CUSTOMER_ID"]),
            terminal_id=int(row["TERMINAL_ID"]),
            tx_amount=float(row["tx_amount"]),
            fraud_probability=signals_i["model_4_ensemble"],
            alerts=alerts,
            model_signals=signals_i,
            entity_context={"scenario": int(row["TX_FRAUD_SCENARIO"])},
        )

        action_counts[feedback_pkg.recommended_action] += 1
        priority_counts[feedback_pkg.investigation_priority] += 1

        if is_fraud:
            composite_scores_fraud.append(feedback_pkg.composite_risk_score)
        else:
            composite_scores_legit.append(feedback_pkg.composite_risk_score)

        # Retain sample packages across different fraud scenarios
        if len(sample_packages) < 12 and feedback_pkg.multi_model_agreement_count >= 2 and is_fraud:
            sample_packages.append(feedback_pkg.to_dict())

    compression_ratio = float(total_alerts_emitted / transactions_with_alerts) if transactions_with_alerts > 0 else 1.0

    summary_results = {
        "total_transactions_evaluated": len(eval_df),
        "total_frauds": int(np.sum(y_test == 1)),
        "transactions_triggering_alerts": transactions_with_alerts,
        "multi_alert_correlated_transactions": multi_alert_transactions,
        "total_atomic_alerts_emitted": total_alerts_emitted,
        "alert_compression_factor": round(compression_ratio, 2),
        "alert_trigger_counts_by_name": dict(alert_name_counts),
        "alert_counts_by_category": dict(alert_category_counts),
        "alert_counts_by_severity": dict(alert_severity_counts),
        "decision_actions_distribution": dict(action_counts),
        "investigation_priorities_distribution": dict(priority_counts),
        "composite_scores": {
            "fraud_mean": round(float(np.mean(composite_scores_fraud)), 2),
            "fraud_median": round(float(np.median(composite_scores_fraud)), 2),
            "legit_mean": round(float(np.mean(composite_scores_legit)), 2),
            "legit_median": round(float(np.median(composite_scores_legit)), 2),
        },
        "co_occurrences": {k: dict(v) for k, v in alert_co_occurrences.items()},
    }

    # Save summary
    with open(processed_dir / "alerts_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)

    # Save sample feedback packages
    with open(processed_dir / "sample_feedback_packages.json", "w", encoding="utf-8") as f:
        json.dump(sample_packages, f, indent=2)

    logger.info("==========================================================")
    logger.info("   ALERTS & SIGNAL PROCESSING LAYER RESULTS SUMMARY       ")
    logger.info("==========================================================")
    logger.info("Total Transactions Evaluated: %d", len(eval_df))
    logger.info("Total Atomic Alerts Emitted: %d", total_alerts_emitted)
    logger.info("Transactions with Alerts: %d (Multi-alert: %d)", transactions_with_alerts, multi_alert_transactions)
    logger.info("Alert Compression Ratio: %.2fx (Atomic Alerts -> Unified Packages)", compression_ratio)
    logger.info("Action Routing: %s", dict(action_counts))
    logger.info("Investigation Priorities: %s", dict(priority_counts))
    logger.info("Mean Composite Score - Fraud: %.2f | Legit: %.2f",
                summary_results["composite_scores"]["fraud_mean"],
                summary_results["composite_scores"]["legit_mean"])
    logger.info("Completed in %.2f seconds", time.time() - t0)


if __name__ == "__main__":
    main()
