"""Synthetic unit tests for FraudMind Phase 4 Graph Intelligence Engine."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.data_processing.mapping_config import DatasetMappingConfig
from app.data_processing.pipeline import run_canonical_pipeline
from app.graph_engine import (
    GraphConfig,
    GraphIntelligenceEngine,
    GraphUnsupportedError,
    check_graph_capability,
    run_graph_pipeline,
)


def _make_rich_graph_df() -> pd.DataFrame:
    """Synthetic canonical transaction set with cycle, hub, repeats, and disconnected pair."""
    rows = [
        # Circular flow: A -> B -> C -> A (repeated edge A -> B)
        ("T1", 1.0, "TRANSFER", 100.0, "A", "B"),
        ("T2", 2.0, "TRANSFER", 120.0, "A", "B"),
        ("T3", 3.0, "TRANSFER", 200.0, "B", "C"),
        ("T4", 4.0, "TRANSFER", 190.0, "C", "A"),
        # Hub account H sending to 6 distinct recipients
        ("T5", 1.0, "PAYMENT", 50.0, "H", "R1"),
        ("T6", 1.0, "PAYMENT", 50.0, "H", "R2"),
        ("T7", 1.0, "PAYMENT", 50.0, "H", "R3"),
        ("T8", 1.0, "PAYMENT", 50.0, "H", "R4"),
        ("T9", 1.0, "PAYMENT", 50.0, "H", "R5"),
        ("T10", 1.0, "PAYMENT", 50.0, "H", "R6"),
        # Concentrated repeated flow: S -> M (high volume, 100% single counterparty)
        ("T11", 1.0, "TRANSFER", 5000.0, "S", "M"),
        ("T12", 2.0, "TRANSFER", 5000.0, "S", "M"),
        ("T13", 3.0, "TRANSFER", 5000.0, "S", "M"),
        # Disconnected component: X -> Y
        ("T14", 5.0, "PAYMENT", 15.0, "X", "Y"),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "transaction_id",
            "time_step",
            "transaction_type",
            "amount",
            "origin_account_id",
            "destination_account_id",
        ],
    )


def test_graph_features_and_pattern_detection_on_synthetic_data() -> None:
    df = _make_rich_graph_df()
    cfg = GraphConfig(
        min_repeat_edge_count=2,
        concentration_ratio_threshold=0.85,
        high_degree_quantile=0.8,
        high_volume_quantile=0.8,
        high_frequency_quantile=0.8,
        max_cycle_depth=4,
        min_group_size=3,
    )
    engine = GraphIntelligenceEngine(cfg)
    result, graph = engine.analyze_dataframe(
        df, dataset_name="synthetic_graph", time_col="time_step", time_unit="hour"
    )

    assert result.total_input_rows == 14
    assert result.valid_edge_rows == 14
    assert result.skipped_missing_id_rows == 0
    assert result.unique_directed_edges_full == 11  # A->B (2x) and S->M (3x) aggregated

    af = result.account_features.set_index("account_id")
    # Verify degree, repeat counts, and ratios
    assert int(af.loc["A", "out_degree"]) == 2
    assert int(af.loc["A", "in_degree"]) == 1
    assert int(af.loc["A", "repeated_out_tx_count"]) == 1
    assert int(af.loc["H", "out_unique_counterparties"]) == 6
    assert float(af.loc["S", "top_counterparty_share"]) == pytest.approx(1.0)
    assert float(af.loc["S", "incoming_total_amount"]) == 0.0
    assert float(af.loc["S", "outgoing_total_amount"]) == 15_000.0
    assert float(af.loc["A", "in_out_amount_ratio"]) == pytest.approx(190.0 / 220.0)

    indicator_names = {ind.indicator_name for ind in result.indicators}
    assert "potential_circular_flow" in indicator_names
    assert "concentrated_transaction_flow" in indicator_names
    assert "high_counterparty_connectivity" in indicator_names
    assert "unusually_high_volume" in indicator_names
    assert "high_frequency_transfers" in indicator_names
    assert "unusual_connected_group" in indicator_names

    # Every indicator must be an uncalibrated heuristic with evidence & refs
    for ind in result.indicators:
        assert ind.score_type == "uncalibrated_heuristic"
        assert 0.0 <= ind.indicator_score <= 1.0
        assert isinstance(ind.evidence, dict) and ind.evidence
        assert isinstance(ind.transaction_refs, list)
        assert ind.explanation

    # Disconnected neighborhood around X returns only X and Y
    nb = engine.investigate_neighborhood(graph, "X", max_hops=2, max_nodes=10)
    nb_ids = {n["account_id"] for n in nb.nodes}
    assert nb_ids == {"X", "Y"}
    assert nb.truncated is False

    # Missing seed account returns empty cleanly
    empty_nb = engine.investigate_neighborhood(graph, "NONEXISTENT")
    assert empty_nb.nodes == [] and empty_nb.edges == []


def test_missing_account_ids_are_handled_safely() -> None:
    df = pd.DataFrame(
        {
            "origin_account_id": ["A", None, "B", "C", "D"],
            "destination_account_id": ["B", "C", None, "D", "A"],
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    engine = GraphIntelligenceEngine(GraphConfig(min_graph_id_coverage=0.50))
    result, _ = engine.analyze_dataframe(df, dataset_name="partial_ids")
    assert result.total_input_rows == 5
    assert result.valid_edge_rows == 3
    assert result.skipped_missing_id_rows == 2
    assert any("Skipped 2" in w for w in result.warnings)


def test_bounded_graph_truncation_limits_nodes_and_edges() -> None:
    df = _make_rich_graph_df()
    cfg = GraphConfig(max_nodes=4, max_edges=3, max_cycle_depth=3, min_group_size=2)
    engine = GraphIntelligenceEngine(cfg)
    result, graph = engine.analyze_dataframe(df, dataset_name="bounded_test")

    assert result.bounded_graph_nodes <= 4
    assert result.bounded_graph_edges <= 3
    assert result.nodes_truncated or result.edges_truncated
    assert result.unique_directed_edges_full == 11  # Full aggregation still preserved
    assert any("truncated" in w.lower() for w in result.warnings)

    # Neighborhood node limit enforced
    nb = engine.investigate_neighborhood(graph, "A", max_hops=4, max_nodes=2)
    assert len(nb.nodes) <= 2


def test_unsupported_dataset_without_account_ids_raises_clear_error(tmp_path: Path) -> None:
    csv_path = tmp_path / "no_ids.csv"
    pd.DataFrame({"amt": [10.0, 20.0, 30.0], "lbl": [0, 1, 0]}).to_csv(csv_path, index=False)
    mapping_path = tmp_path / "mapping.json"
    cfg = DatasetMappingConfig(
        dataset_name="card_no_ids",
        confirmed=True,
        column_map={"amount": "amt", "fraud_label": "lbl"},
    )
    mapping_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    out_dir = tmp_path / "processed"
    run_canonical_pipeline(
        raw_path=csv_path, output_dir=out_dir, mapping_config_path=mapping_path
    )
    manifest_path = out_dir / "card_no_ids_manifest.json"

    with pytest.raises(GraphUnsupportedError, match="unsupported"):
        run_graph_pipeline(manifest_path, output_dir=tmp_path / "graph_out")

    with pytest.raises(GraphUnsupportedError):
        check_graph_capability({"can_run_graph_analysis": False, "dataset_name": "x"})


def test_custom_column_mapping_end_to_end_manifest_integration(tmp_path: Path) -> None:
    csv_path = tmp_path / "custom_graph.csv"
    pd.DataFrame(
        {
            "from_acct": ["U1", "U2", "U3", "U1"],
            "to_acct": ["U2", "U3", "U1", "U2"],
            "val": [100.0, 95.0, 90.0, 110.0],
            "tx_id": ["X1", "X2", "X3", "X4"],
        }
    ).to_csv(csv_path, index=False)
    mapping_path = tmp_path / "map.json"
    cfg = DatasetMappingConfig(
        dataset_name="custom_ledger",
        confirmed=True,
        column_map={
            "origin_account_id": "from_acct",
            "destination_account_id": "to_acct",
            "amount": "val",
            "transaction_id": "tx_id",
        },
        amount_unit="major_unit",
        default_currency="USD",
    )
    mapping_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    proc_dir = tmp_path / "processed"
    run_canonical_pipeline(
        raw_path=csv_path, output_dir=proc_dir, mapping_config_path=mapping_path
    )

    summary = run_graph_pipeline(
        proc_dir / "custom_ledger_manifest.json",
        output_dir=tmp_path / "graph_out",
        config=GraphConfig(min_group_size=3, max_cycle_depth=4),
    )
    assert summary["dataset_name"] == "custom_ledger"
    assert summary["default_currency"] == "USD"
    assert summary["indicator_counts"].get("potential_circular_flow", 0) >= 1
    assert Path(summary["artifacts"]["account_features_parquet"]).is_file()
    assert Path(summary["artifacts"]["edge_aggregates_parquet"]).is_file()
    assert Path(summary["artifacts"]["indicators_json"]).is_file()
    assert Path(summary["artifacts"]["groups_json"]).is_file()

