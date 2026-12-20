"""High-level GraphIntelligenceEngine service and reproducible CLI runner."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import pandas as pd

from app.graph_engine.features import compute_account_graph_features
from app.graph_engine.graph_builder import (
    DirectedTransactionGraph,
    aggregate_directed_edges,
    load_graph_frame_from_manifest,
    prepare_valid_edges,
)
from app.graph_engine.models import (
    GraphAnalysisResult,
    GraphConfig,
    GraphUnsupportedError,
    NeighborhoodSubgraph,
)
from app.graph_engine.patterns import detect_suspicious_patterns

DEFAULT_GRAPH_OUTPUT_DIR: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "graph"
)


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024, 2)


class GraphIntelligenceEngine:
    """Dataset-independent graph intelligence interface ready for future API integration."""

    def __init__(self, config: GraphConfig | None = None) -> None:
        self.config = config or GraphConfig()
        self.config.validate()

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        *,
        dataset_name: str = "custom",
        time_col: str | None = None,
        time_unit: str = "none",
        amount_unit: str = "unspecified",
        default_currency: str | None = None,
    ) -> tuple[GraphAnalysisResult, DirectedTransactionGraph]:
        """Analyze a canonical DataFrame and return metrics, indicators, and bounded graph."""
        t0 = time.perf_counter()
        warnings: list[str] = []

        valid_df, total_rows, skipped_rows, _ = prepare_valid_edges(
            df,
            min_graph_id_coverage=self.config.min_graph_id_coverage,
            time_col=time_col,
        )
        if skipped_rows > 0:
            warnings.append(
                f"Skipped {skipped_rows:,} row(s) missing origin or destination account IDs."
            )

        edge_df = aggregate_directed_edges(
            valid_df,
            time_col=time_col,
            sample_refs_per_edge=self.config.sample_refs_per_edge,
        )
        account_features = compute_account_graph_features(edge_df, time_unit=time_unit)

        graph = DirectedTransactionGraph.from_edge_aggregates(edge_df, self.config)
        if graph.nodes_truncated or graph.edges_truncated:
            warnings.append(
                f"Bounded in-memory graph truncated to {len(graph.nodes):,} nodes and "
                f"{graph.edge_count:,} edges (full aggregated graph has "
                f"{len(account_features):,} accounts and {len(edge_df):,} directed edges). "
                "Account-level features reflect the FULL valid edge set; cycle/group/neighborhood "
                "traversals reflect the bounded graph."
            )

        indicators, groups = detect_suspicious_patterns(
            account_features, graph, self.config
        )

        result = GraphAnalysisResult(
            dataset_name=dataset_name,
            total_input_rows=total_rows,
            valid_edge_rows=int(len(valid_df)),
            skipped_missing_id_rows=skipped_rows,
            unique_accounts_full=int(len(account_features)),
            unique_directed_edges_full=int(len(edge_df)),
            bounded_graph_nodes=int(len(graph.nodes)),
            bounded_graph_edges=int(graph.edge_count),
            nodes_truncated=graph.nodes_truncated,
            edges_truncated=graph.edges_truncated,
            amount_unit=amount_unit,
            default_currency=default_currency,
            time_unit=time_unit,
            account_features=account_features,
            edge_aggregates=edge_df,
            indicators=indicators,
            groups=groups,
            warnings=warnings,
            runtime_seconds=round(time.perf_counter() - t0, 3),
            peak_rss_mb=_peak_rss_mb(),
        )
        return result, graph

    def analyze_from_manifest(
        self,
        manifest_path: str | Path,
        *,
        nrows: int | None = None,
    ) -> tuple[GraphAnalysisResult, DirectedTransactionGraph]:
        """Run capability-checked graph analysis directly from a Phase 2 canonical manifest."""
        manifest_file = Path(manifest_path).expanduser().resolve()
        if not manifest_file.is_file():
            raise FileNotFoundError(f"Canonical manifest not found: {manifest_file}")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        caps = manifest["capabilities"]

        df, time_col = load_graph_frame_from_manifest(manifest, nrows=nrows)
        return self.analyze_dataframe(
            df,
            dataset_name=str(caps.get("dataset_name", "unknown")),
            time_col=time_col,
            time_unit=str(caps.get("time_unit", "none")),
            amount_unit=str(caps.get("amount_unit", "unspecified")),
            default_currency=caps.get("default_currency"),
        )

    def investigate_neighborhood(
        self,
        graph: DirectedTransactionGraph,
        account_id: str,
        *,
        max_hops: int | None = None,
        max_nodes: int | None = None,
    ) -> NeighborhoodSubgraph:
        """Extract a bounded ego-graph around an account ID for investigation."""
        return graph.extract_neighborhood(
            account_id,
            max_hops=max_hops or self.config.default_neighborhood_hops,
            max_nodes=max_nodes or self.config.default_neighborhood_max_nodes,
        )


def run_graph_pipeline(
    manifest_path: str | Path,
    *,
    output_dir: str | Path = DEFAULT_GRAPH_OUTPUT_DIR,
    config: GraphConfig | None = None,
    nrows: int | None = None,
) -> dict[str, Any]:
    """Execute graph analysis and persist Parquet/JSON artifacts under ``output_dir``."""
    engine = GraphIntelligenceEngine(config=config)
    result, _ = engine.analyze_from_manifest(manifest_path, nrows=nrows)

    slug = "".join(
        ch if ch.isalnum() or ch in {"_", "-"} else "_"
        for ch in result.dataset_name.lower()
    )
    out = Path(output_dir) / slug
    out.mkdir(parents=True, exist_ok=True)

    accounts_path = out / "graph_account_features.parquet"
    edges_path = out / "graph_edge_aggregates.parquet"
    indicators_path = out / "graph_indicators.json"
    groups_path = out / "graph_groups.json"
    manifest_out = out / "graph_manifest.json"

    result.account_features.to_parquet(accounts_path, index=False)
    result.edge_aggregates.to_parquet(edges_path, index=False)
    indicators_path.write_text(
        json.dumps([i.to_dict() for i in result.indicators], indent=2), encoding="utf-8"
    )
    groups_path.write_text(
        json.dumps([g.to_dict() for g in result.groups], indent=2), encoding="utf-8"
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sampled_nrows": nrows,
        **result.summary_dict(),
        "artifacts": {
            "account_features_parquet": str(accounts_path.resolve()),
            "edge_aggregates_parquet": str(edges_path.resolve()),
            "indicators_json": str(indicators_path.resolve()),
            "groups_json": str(groups_path.resolve()),
        },
    }
    manifest_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run FraudMind Phase 4 dataset-independent Graph Intelligence Engine."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GRAPH_OUTPUT_DIR)
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=50_000)
    parser.add_argument("--max-edges", type=int, default=100_000)
    parser.add_argument("--max-cycle-depth", type=int, default=4)
    parser.add_argument("--max-cycles", type=int, default=50)
    args = parser.parse_args(argv)

    cfg = GraphConfig(
        max_nodes=args.max_nodes,
        max_edges=args.max_edges,
        max_cycle_depth=args.max_cycle_depth,
        max_cycles_found=args.max_cycles,
    )
    try:
        summary = run_graph_pipeline(
            args.manifest, output_dir=args.output_dir, config=cfg, nrows=args.nrows
        )
    except GraphUnsupportedError as exc:
        print(f"Graph analysis unsupported: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive CLI reporting
        print(f"Graph analysis failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 4 graph analysis completed.")
    print(f"  Dataset:       {summary['dataset_name']}")
    print(f"  Input rows:    {summary['total_input_rows']:,}")
    print(f"  Full accounts: {summary['unique_accounts_full']:,}")
    print(f"  Full edges:    {summary['unique_directed_edges_full']:,}")
    print(f"  Bounded graph: {summary['bounded_graph_nodes']:,} nodes / {summary['bounded_graph_edges']:,} edges")
    print(f"  Indicators:    {summary['indicator_total']} ({summary['indicator_counts']})")
    print(f"  Groups:        {summary['group_count']}")
    print(f"  Runtime (s):   {summary['runtime_seconds']}")
    print(f"  Peak RSS (MiB):{summary['peak_rss_mb']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

