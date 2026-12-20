"""Data models and configuration for FraudMind's Graph Intelligence Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd


class GraphUnsupportedError(ValueError):
    """Raised when a dataset lacks sufficient account IDs for graph analysis."""


@dataclass
class GraphConfig:
    """Bounded thresholds and safety limits for scalable graph analysis."""

    # Bounded in-memory adjacency graph limits (prevents unbounded NetworkX-style blowup)
    max_nodes: int = 50_000
    max_edges: int = 100_000
    sample_refs_per_edge: int = 5

    # Pattern search limits
    max_cycle_depth: int = 4
    max_cycles_found: int = 50
    max_cycle_start_nodes: int = 500
    min_repeat_edge_count: int = 2
    concentration_ratio_threshold: float = 0.85
    min_group_size: int = 3
    max_groups_reported: int = 50

    # Quantile-based relative outlier thresholds
    high_degree_quantile: float = 0.995
    high_volume_quantile: float = 0.995
    high_frequency_quantile: float = 0.995
    max_indicators_per_type: int = 100

    # Neighborhood query defaults
    default_neighborhood_hops: int = 2
    default_neighborhood_max_nodes: int = 50

    # Coverage fallback threshold when running directly on a DataFrame without a manifest
    min_graph_id_coverage: float = 0.50

    def validate(self) -> None:
        if self.max_nodes <= 0 or self.max_edges <= 0:
            raise ValueError("max_nodes and max_edges must be positive integers.")
        if not (2 <= self.max_cycle_depth <= 6):
            raise ValueError("max_cycle_depth must be between 2 and 6.")
        if self.max_cycles_found < 0:
            raise ValueError("max_cycles_found must be non-negative.")
        if not (0.0 < self.concentration_ratio_threshold <= 1.0):
            raise ValueError("concentration_ratio_threshold must be in (0.0, 1.0].")
        if self.min_group_size < 2:
            raise ValueError("min_group_size must be at least 2.")
        for name in ("high_degree_quantile", "high_volume_quantile", "high_frequency_quantile"):
            val = getattr(self, name)
            if not (0.5 <= val < 1.0):
                raise ValueError(f"{name} must be in [0.5, 1.0).")


@dataclass
class GraphIndicator:
    """Transparent, explainable heuristic graph risk indicator (NOT a fraud probability)."""

    indicator_name: str
    account_id: str
    evidence: dict[str, Any]
    transaction_refs: list[str]
    indicator_score: float
    explanation: str
    score_type: str = "uncalibrated_heuristic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConnectedGroupSummary:
    """Summary of an unusual connected component discovered within the bounded graph."""

    group_id: str
    node_count: int
    edge_count: int
    total_tx_count: int
    total_volume: float
    repeated_edge_count: int
    sample_accounts: list[str]
    sample_transaction_refs: list[str]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NeighborhoodSubgraph:
    """Bounded k-hop ego-graph JSON payload suitable for future API integration."""

    seed_account_id: str
    max_hops: int
    max_nodes: int
    truncated: bool
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphAnalysisResult:
    """Complete output of a dataset-independent graph intelligence analysis run."""

    dataset_name: str
    total_input_rows: int
    valid_edge_rows: int
    skipped_missing_id_rows: int
    unique_accounts_full: int
    unique_directed_edges_full: int
    bounded_graph_nodes: int
    bounded_graph_edges: int
    nodes_truncated: bool
    edges_truncated: bool
    amount_unit: str
    default_currency: str | None
    time_unit: str
    account_features: pd.DataFrame
    edge_aggregates: pd.DataFrame
    indicators: list[GraphIndicator]
    groups: list[ConnectedGroupSummary]
    warnings: list[str] = field(default_factory=list)
    runtime_seconds: float = 0.0
    peak_rss_mb: float = 0.0

    def summary_dict(self) -> dict[str, Any]:
        indicator_counts: dict[str, int] = {}
        for ind in self.indicators:
            indicator_counts[ind.indicator_name] = (
                indicator_counts.get(ind.indicator_name, 0) + 1
            )
        return {
            "dataset_name": self.dataset_name,
            "total_input_rows": self.total_input_rows,
            "valid_edge_rows": self.valid_edge_rows,
            "skipped_missing_id_rows": self.skipped_missing_id_rows,
            "unique_accounts_full": self.unique_accounts_full,
            "unique_directed_edges_full": self.unique_directed_edges_full,
            "bounded_graph_nodes": self.bounded_graph_nodes,
            "bounded_graph_edges": self.bounded_graph_edges,
            "nodes_truncated": self.nodes_truncated,
            "edges_truncated": self.edges_truncated,
            "amount_unit": self.amount_unit,
            "default_currency": self.default_currency,
            "time_unit": self.time_unit,
            "indicator_total": len(self.indicators),
            "indicator_counts": indicator_counts,
            "group_count": len(self.groups),
            "warnings": self.warnings,
            "runtime_seconds": self.runtime_seconds,
            "peak_rss_mb": self.peak_rss_mb,
            "score_disclaimer": (
                "All indicator_score values are uncalibrated heuristics (0.0-1.0). "
                "They are NOT fraud probabilities and do NOT label accounts as fraudulent."
            ),
        }

