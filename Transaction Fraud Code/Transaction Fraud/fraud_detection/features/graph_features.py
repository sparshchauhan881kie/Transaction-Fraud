"""Graph and network relationship features module (Step 14)."""

from abc import ABC, abstractmethod
import numpy as np
import polars as pl


class GraphEngineInterface(ABC):
    """Abstract interface for graph database integrations (e.g., Neo4j, Amazon Neptune)."""

    @abstractmethod
    def fetch_fraud_neighbor_count(self, entity_id: int, entity_type: str, timestamp: float) -> int:
        """Point-in-time count of known fraud neighbors within 2 hops."""
        pass

    @abstractmethod
    def fetch_community_fraud_rate(self, community_id: int, timestamp: float) -> float:
        """Point-in-time historical fraud rate within entity's graph community."""
        pass

    @abstractmethod
    def fetch_graph_distance_to_known_fraud(self, entity_id: int, entity_type: str, timestamp: float) -> int:
        """Shortest path distance to confirmed fraudulent node."""
        pass

    @abstractmethod
    def fetch_pagerank(self, entity_id: int, timestamp: float) -> float:
        """Historical dynamic PageRank score."""
        pass


def extract_graph_features(
    df_sorted: pl.DataFrame,
    rel_features: pl.DataFrame,
) -> pl.DataFrame:
    """Extract point-in-time bipartite transaction graph features (Customer <-> Terminal).

    Features created:
    - customer_terminal_degree: Cumulative distinct terminals visited by customer prior to this tx
    - terminal_customer_degree: Cumulative distinct customers seen at terminal prior to this tx
    - customer_unique_terminal_count: Total distinct terminals for customer up to this tx
    - terminal_unique_customer_count: Total distinct customers for terminal up to this tx
    - customer_terminal_frequency: Fraction of customer's prior activity at this specific terminal

    Strict point-in-time guarantees:
    - Only transactions strictly preceding the current one contribute to node degrees and edges.
    """
    pair_count_arr = rel_features["customer_terminal_tx_count"].to_numpy()
    is_new_pair_arr = (pair_count_arr == 0).astype(np.int32)

    df_temp = df_sorted.select([
        "CUSTOMER_ID",
        "TERMINAL_ID",
    ]).with_columns(pl.Series("is_new_pair", is_new_pair_arr))

    # Cumulative distinct nodes strictly prior
    res = df_temp.select([
        pl.col("is_new_pair").shift(1).cum_sum().over("CUSTOMER_ID").fill_null(0).alias("customer_terminal_degree"),
        pl.col("is_new_pair").shift(1).cum_sum().over("TERMINAL_ID").fill_null(0).alias("terminal_customer_degree"),
        pl.col("is_new_pair").shift(1).cum_sum().over("CUSTOMER_ID").fill_null(0).alias("customer_unique_terminal_count"),
        pl.col("is_new_pair").shift(1).cum_sum().over("TERMINAL_ID").fill_null(0).alias("terminal_unique_customer_count"),
    ])

    c_prior_arr = df_sorted.select(pl.int_range(0, pl.len()).over("CUSTOMER_ID").alias("c_prior"))["c_prior"].to_numpy()
    pair_freq_arr = np.zeros(len(df_sorted), dtype=np.float64)
    valid_mask = c_prior_arr > 0
    pair_freq_arr[valid_mask] = pair_count_arr[valid_mask] / c_prior_arr[valid_mask]

    return res.with_columns(pl.Series("customer_terminal_frequency", pair_freq_arr))
