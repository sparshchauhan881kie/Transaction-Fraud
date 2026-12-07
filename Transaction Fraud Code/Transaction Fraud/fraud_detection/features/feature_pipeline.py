"""Master feature pipeline orchestrator."""

from typing import Any
import logging
import time
import polars as pl

from .transaction_features import extract_transaction_features
from .customer_features import extract_customer_features
from .velocity_features import extract_velocity_features
from .recency_features import extract_recency_features
from .terminal_features import extract_terminal_features, extract_lagged_terminal_risk_features
from .relationship_features import extract_relationship_features
from .temporal_features import extract_temporal_features
from .anomaly_features import extract_anomaly_features
from .graph_features import extract_graph_features

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """Orchestrates end-to-end point-in-time fraud feature engineering."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.feature_families: dict[str, list[str]] = {}
        self.all_feature_names: list[str] = []

    def fit_transform(self, df_raw: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Transform raw transactions into point-in-time features and metadata.

        Args:
            df_raw: Raw transactions DataFrame with expected 9 columns.

        Returns:
            tuple: (features_df, metadata_and_targets_df)
                - features_df: DataFrame containing ONLY engineered predictive features X (zero target or scenario).
                - metadata_and_targets_df: DataFrame containing TRANSACTION_ID, TX_DATETIME, TX_FRAUD, TX_FRAUD_SCENARIO, etc.
        """
        logger.info("Starting chronological feature extraction on %s transactions...", f"{len(df_raw):,}")
        t0 = time.time()

        # Step 2: Sort chronologically by TX_DATETIME and TRANSACTION_ID
        df_sorted = df_raw.sort(["TX_DATETIME", "TRANSACTION_ID"]).with_columns(
            pl.int_range(0, pl.len()).alias("__orig_idx__")
        )

        # Step 3: Base Transaction features
        logger.info("Extracting Base Transaction features...")
        t_step = time.time()
        tx_feat = extract_transaction_features(df_sorted)
        self.feature_families["Transaction"] = list(tx_feat.columns)
        logger.info("Transaction features extracted in %.2fs (%d features)", time.time() - t_step, len(tx_feat.columns))

        # Step 4 & 12: Customer Behavior & Diversity features
        logger.info("Extracting Customer Behavior features...")
        t_step = time.time()
        cust_feat = extract_customer_features(df_sorted)
        self.feature_families["Customer"] = list(cust_feat.columns)
        logger.info("Customer features extracted in %.2fs (%d features)", time.time() - t_step, len(cust_feat.columns))

        # Step 6: Customer Velocity features
        logger.info("Extracting Customer Velocity features...")
        t_step = time.time()
        vel_feat = extract_velocity_features(df_sorted, cust_features=cust_feat)
        self.feature_families["Velocity"] = list(vel_feat.columns)
        logger.info("Velocity features extracted in %.2fs (%d features)", time.time() - t_step, len(vel_feat.columns))

        # Step 7: Customer Recency features
        logger.info("Extracting Customer Recency features...")
        t_step = time.time()
        rec_feat = extract_recency_features(df_sorted)
        self.feature_families["Recency"] = list(rec_feat.columns)
        logger.info("Recency features extracted in %.2fs (%d features)", time.time() - t_step, len(rec_feat.columns))

        # Step 8, 9, 10: Terminal Historical & Diversity features
        logger.info("Extracting Terminal features...")
        t_step = time.time()
        term_feat = extract_terminal_features(df_sorted)
        self.feature_families["Terminal"] = list(term_feat.columns)
        logger.info("Terminal features extracted in %.2fs (%d features)", time.time() - t_step, len(term_feat.columns))

        # Lagged Terminal Fraud Risk features (7-day reporting delay, solving Scenario 2)
        logger.info("Extracting Lagged Terminal Risk features (7-day feedback delay)...")
        t_step = time.time()
        term_risk_feat = extract_lagged_terminal_risk_features(df_sorted, delay_days=7)
        self.feature_families["TerminalRisk"] = list(term_risk_feat.columns)
        logger.info("Lagged Terminal Risk features extracted in %.2fs (%d features)", time.time() - t_step, len(term_risk_feat.columns))

        # Step 11 & 12: Relationship features
        logger.info("Extracting Customer x Terminal Relationship features...")
        t_step = time.time()
        rel_feat = extract_relationship_features(df_sorted)
        self.feature_families["Relationship"] = list(rel_feat.columns)
        logger.info("Relationship features extracted in %.2fs (%d features)", time.time() - t_step, len(rel_feat.columns))

        # Step 13: Temporal features
        logger.info("Extracting Temporal Habitual features...")
        t_step = time.time()
        temp_feat = extract_temporal_features(df_sorted)
        self.feature_families["Temporal"] = list(temp_feat.columns)
        logger.info("Temporal features extracted in %.2fs (%d features)", time.time() - t_step, len(temp_feat.columns))

        # Step 5 & 10: Anomaly features
        logger.info("Extracting Amount Anomaly features...")
        t_step = time.time()
        anom_feat = extract_anomaly_features(df_sorted, cust_features=cust_feat, term_features=term_feat)
        self.feature_families["Anomaly"] = list(anom_feat.columns)
        logger.info("Anomaly features extracted in %.2fs (%d features)", time.time() - t_step, len(anom_feat.columns))

        # Step 14: Graph features
        logger.info("Extracting Graph / Network features...")
        t_step = time.time()
        graph_feat = extract_graph_features(df_sorted, rel_features=rel_feat)
        self.feature_families["Graph"] = list(graph_feat.columns)
        logger.info("Graph features extracted in %.2fs (%d features)", time.time() - t_step, len(graph_feat.columns))

        # Horizontal concatenation of feature matrix X
        feature_blocks = [
            tx_feat,
            cust_feat,
            vel_feat,
            rec_feat,
            term_feat,
            term_risk_feat,
            rel_feat,
            temp_feat,
            anom_feat,
            graph_feat,
        ]

        # Ensure unique column names across blocks
        X_df = pl.concat(feature_blocks, how="horizontal")
        self.all_feature_names = list(X_df.columns)

        # Metadata and target container (strictly segregated from X)
        meta_df = df_sorted.select([
            "TRANSACTION_ID",
            "TX_DATETIME",
            "CUSTOMER_ID",
            "TERMINAL_ID",
            "TX_FRAUD",
            "TX_FRAUD_SCENARIO",
        ])

        total_time = time.time() - t0
        logger.info(
            "Feature pipeline completed in %.2fs. Total features extracted: %d",
            total_time,
            len(self.all_feature_names),
        )

        return X_df, meta_df
