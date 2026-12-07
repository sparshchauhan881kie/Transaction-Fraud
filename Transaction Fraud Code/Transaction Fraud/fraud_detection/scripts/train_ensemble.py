"""CLI script to train advanced Ensemble Model (LightGBM + XGBoost) and evaluate 3-Tier Policy."""

from pathlib import Path
import json
import logging
import sys
import time
import numpy as np
import pandas as pd
import polars as pl

from fraud_detection.config import load_config
from fraud_detection.models.ensemble_model import FraudEnsembleModel
from fraud_detection.models.decision_policy import FraudDecisionPolicy
from fraud_detection.evaluation.scenario_evaluator import evaluate_fraud_scenarios

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_ensemble")


def add_advanced_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute point-in-time cross-risk, turnover, acceleration, and burst interaction features."""
    return df.with_columns([
        # 1. Cross risk interaction: customer amount anomaly x terminal confirmed risk
        (pl.col("amount_vs_customer_median") * pl.col("terminal_fraud_risk_7d_lag7")).alias("amount_anomaly_x_terminal_risk"),
        # 2. Terminal spend anomaly: current amount vs terminal 30d typical average
        (pl.col("tx_amount") / (pl.col("terminal_avg_amount_30d") + 1.0)).alias("amount_vs_terminal_avg_30d_ratio"),
        # 3. Terminal customer diversity turnover: unique customers vs total transaction volume
        (pl.col("terminal_unique_customers_24h") / (pl.col("terminal_tx_count_24h") + 1.0)).alias("terminal_customer_turnover_24h"),
        (pl.col("terminal_unique_customers_7d") / (pl.col("terminal_tx_count_7d") + 1.0)).alias("terminal_customer_turnover_7d"),
        # 4. Customer velocity acceleration (15min burst velocity annualized vs 1-hour cadence)
        ((pl.col("customer_tx_count_15min") * 4.0) / (pl.col("customer_tx_count_1h") + 1.0)).alias("customer_velocity_acceleration"),
        # 5. New customer card arriving at a known compromised terminal
        (pl.col("is_new_customer_terminal") * pl.col("terminal_fraud_risk_14d_lag7")).alias("new_customer_on_risky_terminal"),
        # 6. Customer spend burst ratio (1h spend / 24h spend)
        (pl.col("customer_amount_sum_1h") / (pl.col("customer_amount_sum_24h") + 1.0)).alias("customer_spend_burst_ratio"),
        # 7. Terminal spend burst ratio (1h volume / 24h volume)
        (pl.col("terminal_amount_sum_1h") / (pl.col("terminal_amount_sum_24h") + 1.0)).alias("terminal_spend_burst_ratio"),
        # 8. High risk terminal threshold indicators
        (pl.col("terminal_fraud_risk_7d_lag7") > 0.05).cast(pl.Float64).alias("terminal_is_high_risk_7d"),
        (pl.col("terminal_fraud_risk_14d_lag7") > 0.05).cast(pl.Float64).alias("terminal_is_high_risk_14d"),
    ])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    logger.info("Starting Advanced Ensemble Model Training and Evaluation Pipeline...")

    config = load_config()
    processed_dir = Path(config["data"]["processed_dir"])

    # Load existing feature catalog
    with open(processed_dir / "feature_columns.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)

    base_feature_cols = catalog["feature_columns"]
    feature_families = catalog.get("feature_families", {})

    # Define advanced feature names and families
    new_features = [
        "amount_anomaly_x_terminal_risk",
        "amount_vs_terminal_avg_30d_ratio",
        "terminal_customer_turnover_24h",
        "terminal_customer_turnover_7d",
        "customer_velocity_acceleration",
        "new_customer_on_risky_terminal",
        "customer_spend_burst_ratio",
        "terminal_spend_burst_ratio",
        "terminal_is_high_risk_7d",
        "terminal_is_high_risk_14d",
    ]

    feature_families["CrossRiskInteraction"] = [
        "amount_anomaly_x_terminal_risk",
        "new_customer_on_risky_terminal",
    ]
    feature_families["TurnoverAndVelocity"] = [
        "amount_vs_terminal_avg_30d_ratio",
        "terminal_customer_turnover_24h",
        "terminal_customer_turnover_7d",
        "customer_velocity_acceleration",
        "customer_spend_burst_ratio",
        "terminal_spend_burst_ratio",
    ]
    feature_families["TerminalRiskFlags"] = [
        "terminal_is_high_risk_7d",
        "terminal_is_high_risk_14d",
    ]

    all_feature_cols = [c for c in base_feature_cols if c not in new_features] + new_features

    # Load datasets
    logger.info("Loading parquet partitions from %s...", processed_dir)
    train_df = pl.read_parquet(processed_dir / "fraud_features_train.parquet")
    val_df = pl.read_parquet(processed_dir / "fraud_features_validation.parquet")
    test_df = pl.read_parquet(processed_dir / "fraud_features_test.parquet")

    # Add advanced features if not already present
    if "amount_anomaly_x_terminal_risk" not in train_df.columns:
        logger.info("Computing and appending 10 advanced features...")
        train_df = add_advanced_features(train_df)
        val_df = add_advanced_features(val_df)
        test_df = add_advanced_features(test_df)

        # Save enriched datasets
        logger.info("Persisting enriched parquet partitions...")
        train_df.write_parquet(processed_dir / "fraud_features_train.parquet")
        val_df.write_parquet(processed_dir / "fraud_features_validation.parquet")
        test_df.write_parquet(processed_dir / "fraud_features_test.parquet")

        # Update feature_columns.json
        with open(processed_dir / "feature_columns.json", "w", encoding="utf-8") as f:
            json.dump({
                "feature_columns": all_feature_cols,
                "feature_count": len(all_feature_cols),
                "feature_families": feature_families,
            }, f, indent=2)

    logger.info("Enriched dataset shapes: Train %s, Val %s, Test %s", train_df.shape, val_df.shape, test_df.shape)
    logger.info("Total predictive features: %d", len(all_feature_cols))

    # Prepare numpy / pandas structures
    X_train = train_df.select(all_feature_cols).to_pandas()
    y_train = train_df["TX_FRAUD"].to_numpy()

    X_val = val_df.select(all_feature_cols).to_pandas()
    y_val = val_df["TX_FRAUD"].to_numpy()

    X_test = test_df.select(all_feature_cols).to_pandas()
    y_test = test_df["TX_FRAUD"].to_numpy()
    scenarios_test = test_df["TX_FRAUD_SCENARIO"].to_numpy()
    amounts_test = test_df["tx_amount"].to_numpy()

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = float(n_neg / n_pos)

    # Instantiate and fit ensemble model
    ensemble = FraudEnsembleModel(
        scale_pos_weight=scale_pos_weight,
        lgb_params={
            "learning_rate": 0.03,
            "n_estimators": 400,
            "max_depth": 8,
            "num_leaves": 127,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        xgb_params={
            "learning_rate": 0.03,
            "n_estimators": 400,
            "max_depth": 7,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
        },
        random_state=42,
    )

    ensemble.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        feature_names=all_feature_cols,
        early_stopping_rounds=30,
    )

    # Evaluate on validation and test
    val_metrics = ensemble.evaluate(X_val, y_val, dataset_name="Validation", top_k=100)
    test_metrics = ensemble.evaluate(X_test, y_test, dataset_name="Test", top_k=100)

    logger.info("=== ENSEMBLE TEST PERFORMANCE ===")
    logger.info("PR-AUC: %.4f | ROC-AUC: %.4f | Precision: %.2f%% | Recall: %.2f%% | F1: %.4f",
                test_metrics["pr_auc"], test_metrics["roc_auc"],
                test_metrics["precision"] * 100, test_metrics["recall"] * 100, test_metrics["f1_score"])

    test_probs = ensemble.predict_proba(X_test)[:, 1]
    logger.info("Test probability quantiles: min=%.4f, p50=%.4f, p95=%.4f, p99=%.4f, p99.9=%.4f, max=%.4f",
                float(np.min(test_probs)), float(np.median(test_probs)),
                float(np.percentile(test_probs, 95)), float(np.percentile(test_probs, 99)),
                float(np.percentile(test_probs, 99.9)), float(np.max(test_probs)))

    # Evaluate sliced attack scenarios
    test_probs = ensemble.predict_proba(X_test)[:, 1]
    test_preds = ensemble.predict(X_test)
    scenario_metrics = evaluate_fraud_scenarios(
        y_true=y_test,
        y_pred=test_preds,
        y_prob=test_probs,
        scenarios=scenarios_test,
    )

    # Evaluate 3-Tier Policy
    logger.info("Evaluating 3-Tier Decision Policy (Auto-Decline vs Step-Up OTP vs Auto-Approve)...")
    policy = FraudDecisionPolicy(
        decline_threshold=ensemble.best_threshold,  # 0.3900: High-confidence hard decline
        challenge_threshold=0.20,                  # 0.2000: Suspicious step-up challenge (SMS OTP)
        otp_fraud_block_rate=0.95,
        otp_legit_pass_rate=0.92,
        challenge_cost=0.10,
        false_decline_cost=15.0,
    )
    policy_results = policy.evaluate_financial_impact(
        fraud_probabilities=test_probs,
        true_labels=y_test,
        tx_amounts=amounts_test,
    )

    # Persist results
    results_payload = {
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "scenario_metrics": scenario_metrics,
        "ensemble_weights": {
            "lightgbm": ensemble.lgb_weight,
            "xgboost": round(1.0 - ensemble.lgb_weight, 2),
        },
        "total_features": len(all_feature_cols),
    }

    with open(processed_dir / "ensemble_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    with open(processed_dir / "decision_policy_results.json", "w", encoding="utf-8") as f:
        json.dump(policy_results, f, indent=2)

    logger.info("Ensemble evaluation and policy results saved to %s", processed_dir)
    logger.info("Total execution elapsed time: %.2f seconds", time.time() - t0)


if __name__ == "__main__":
    main()
