"""FraudMind Phase 4 dataset-independent Graph Intelligence Engine."""

from app.graph_engine.analyzer import GraphIntelligenceEngine, run_graph_pipeline
from app.graph_engine.features import compute_account_graph_features
from app.graph_engine.graph_builder import (
    DirectedTransactionGraph,
    aggregate_directed_edges,
    check_graph_capability,
    prepare_valid_edges,
)
from app.graph_engine.models import (
    ConnectedGroupSummary,
    GraphAnalysisResult,
    GraphConfig,
    GraphIndicator,
    GraphUnsupportedError,
    NeighborhoodSubgraph,
)

__all__ = [
    "ConnectedGroupSummary",
    "DirectedTransactionGraph",
    "GraphAnalysisResult",
    "GraphConfig",
    "GraphIndicator",
    "GraphIntelligenceEngine",
    "GraphUnsupportedError",
    "NeighborhoodSubgraph",
    "aggregate_directed_edges",
    "check_graph_capability",
    "compute_account_graph_features",
    "prepare_valid_edges",
    "run_graph_pipeline",
]
