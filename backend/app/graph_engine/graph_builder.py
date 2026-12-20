"""Memory-bounded directed transaction graph construction using canonical columns."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.graph_engine.models import (
    GraphConfig,
    GraphUnsupportedError,
    NeighborhoodSubgraph,
)

# Canonical columns consumed by the graph engine (labels/post-tx fields NEVER loaded).
REQUIRED_GRAPH_COLUMNS: tuple[str, ...] = (
    "origin_account_id",
    "destination_account_id",
    "amount",
)
OPTIONAL_GRAPH_COLUMNS: tuple[str, ...] = (
    "source_row_id",
    "transaction_id",
    "transaction_type",
    "timestamp",
    "time_step",
    "currency",
)


def check_graph_capability(capabilities: dict[str, Any]) -> None:
    """Validate that DatasetCapabilities permit graph intelligence analysis."""
    if not capabilities.get("can_run_graph_analysis", False):
        origin_cov = capabilities.get("origin_account_coverage", 0.0)
        dest_cov = capabilities.get("destination_account_coverage", 0.0)
        min_cov = capabilities.get("min_graph_id_coverage", 0.5)
        dataset_name = capabilities.get("dataset_name", "unknown")
        raise GraphUnsupportedError(
            f"Graph analysis is unsupported for dataset '{dataset_name}': "
            f"origin_account_coverage={origin_cov:.2%}, "
            f"destination_account_coverage={dest_cov:.2%}, "
            f"required_min_coverage={min_cov:.2%}. "
            "Both origin_account_id and destination_account_id are required."
        )


def load_graph_frame_from_manifest(
    manifest: dict[str, Any],
    *,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, str | None]:
    """Column-project only graph-relevant canonical fields from a Phase 2 Parquet artifact."""
    check_graph_capability(manifest["capabilities"])
    artifacts = manifest.get("artifacts", {})
    parquet_path = Path(artifacts.get("cleaned_parquet") or artifacts.get("features_parquet") or "")
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Canonical Parquet file not found: {parquet_path}")

    import pyarrow.parquet as pq

    available_cols = set(pq.read_schema(parquet_path).names)
    missing_req = [c for c in REQUIRED_GRAPH_COLUMNS if c not in available_cols]
    if missing_req:
        raise GraphUnsupportedError(
            f"Parquet file is missing required canonical graph column(s): {missing_req}"
        )

    read_cols = list(REQUIRED_GRAPH_COLUMNS) + [
        c for c in OPTIONAL_GRAPH_COLUMNS if c in available_cols
    ]
    df = pd.read_parquet(parquet_path, columns=read_cols)
    if nrows is not None:
        if nrows <= 0:
            raise ValueError("nrows must be positive when provided.")
        df = df.head(nrows).copy()

    if "timestamp" in df.columns and df["timestamp"].notna().any():
        time_col: str | None = "timestamp"
    elif "time_step" in df.columns and df["time_step"].notna().any():
        time_col = "time_step"
    else:
        time_col = None
    return df, time_col


def prepare_valid_edges(
    df: pd.DataFrame,
    *,
    min_graph_id_coverage: float = 0.50,
    time_col: str | None = None,
) -> tuple[pd.DataFrame, int, int, str]:
    """Filter rows with both valid origin and destination account IDs safely.

    Returns ``(valid_df, total_rows, skipped_missing_id_rows, ref_col_name)``.
    """
    missing_req = [c for c in REQUIRED_GRAPH_COLUMNS if c not in df.columns]
    if missing_req:
        raise GraphUnsupportedError(
            f"Dataset cannot build a transaction graph; missing column(s): {missing_req}"
        )

    total_rows = int(len(df))
    if total_rows == 0:
        raise GraphUnsupportedError("Dataset contains 0 rows; graph analysis is unsupported.")

    orig = df["origin_account_id"].astype("string").str.strip()
    dest = df["destination_account_id"].astype("string").str.strip()
    orig_valid = orig.notna() & (orig != "")
    dest_valid = dest.notna() & (dest != "")

    orig_cov = float(orig_valid.mean())
    dest_cov = float(dest_valid.mean())
    if orig_cov < min_graph_id_coverage or dest_cov < min_graph_id_coverage:
        raise GraphUnsupportedError(
            f"Insufficient account ID coverage for graph analysis: "
            f"origin={orig_cov:.2%}, destination={dest_cov:.2%}, "
            f"required_min={min_graph_id_coverage:.2%}."
        )

    both_valid = orig_valid & dest_valid
    skipped = int((~both_valid).sum())
    work = df.loc[both_valid].copy()
    work["origin_account_id"] = orig.loc[both_valid].astype(str)
    work["destination_account_id"] = dest.loc[both_valid].astype(str)
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0).astype(
        np.float64
    )
    work["abs_amount"] = np.abs(work["amount"])

    if "transaction_id" in work.columns and work["transaction_id"].notna().any():
        ref_col = "transaction_id"
        work["_tx_ref"] = work["transaction_id"].astype("string").fillna("").astype(str)
    elif "source_row_id" in work.columns:
        ref_col = "source_row_id"
        work["_tx_ref"] = "row_" + work["source_row_id"].astype(str)
    else:
        ref_col = "row_index"
        work["_tx_ref"] = "row_" + work.index.astype(str)

    if time_col is not None and time_col not in work.columns:
        time_col = None

    return work, total_rows, skipped, ref_col


def aggregate_directed_edges(
    valid_df: pd.DataFrame,
    *,
    time_col: str | None = None,
    sample_refs_per_edge: int = 5,
) -> pd.DataFrame:
    """Aggregate transactions into unique directed (origin -> destination) edges."""
    agg_spec: dict[str, Any] = {
        "tx_count": ("amount", "size"),
        "total_amount": ("amount", "sum"),
        "abs_total_amount": ("abs_amount", "sum"),
        "max_abs_amount": ("abs_amount", "max"),
    }
    if time_col is not None and time_col in valid_df.columns:
        agg_spec["min_time"] = (time_col, "min")
        agg_spec["max_time"] = (time_col, "max")

    edge_df = (
        valid_df.groupby(
            ["origin_account_id", "destination_account_id"], sort=False, observed=True
        )
        .agg(**agg_spec)
        .reset_index()
    )

    # Collect a bounded sample of transaction references per directed edge.
    ref_samples = (
        valid_df.groupby(
            ["origin_account_id", "destination_account_id"], sort=False, observed=True
        )["_tx_ref"]
        .head(sample_refs_per_edge)
    )
    ref_df = (
        valid_df.loc[
            ref_samples.index, ["origin_account_id", "destination_account_id", "_tx_ref"]
        ]
        .groupby(
            ["origin_account_id", "destination_account_id"], sort=False, observed=True
        )["_tx_ref"]
        .apply(list)
        .rename("sample_tx_refs")
        .reset_index()
    )
    edge_df = edge_df.merge(
        ref_df, on=["origin_account_id", "destination_account_id"], how="left"
    )

    # Optional transaction type summary (bounded unique values per edge).
    if "transaction_type" in valid_df.columns:
        type_df = (
            valid_df.groupby(
                ["origin_account_id", "destination_account_id"], sort=False, observed=True
            )["transaction_type"]
            .apply(lambda s: sorted({str(v) for v in s.dropna().head(10)}))
            .rename("transaction_types")
            .reset_index()
        )
        edge_df = edge_df.merge(
            type_df, on=["origin_account_id", "destination_account_id"], how="left"
        )

    return edge_df


@dataclass
class DirectedTransactionGraph:
    """Bounded adjacency representation built from aggregated directed edges."""

    outgoing: dict[str, dict[str, dict[str, Any]]]
    incoming: dict[str, dict[str, dict[str, Any]]]
    nodes: set[str]
    edge_count: int
    nodes_truncated: bool
    edges_truncated: bool

    @classmethod
    def from_edge_aggregates(
        cls,
        edge_df: pd.DataFrame,
        config: GraphConfig,
    ) -> DirectedTransactionGraph:
        """Build a bounded directed graph keeping highest-priority edges first."""
        total_edges = int(len(edge_df))
        # Prioritize repeated and high-volume edges when bounding large graphs.
        ordered = edge_df.sort_values(
            ["tx_count", "abs_total_amount"], ascending=[False, False], kind="mergesort"
        )

        outgoing: dict[str, dict[str, dict[str, Any]]] = {}
        incoming: dict[str, dict[str, dict[str, Any]]] = {}
        nodes: set[str] = set()
        edge_count = 0
        nodes_truncated = False
        edges_truncated = False

        for row in ordered.itertuples(index=False):
            if edge_count >= config.max_edges:
                edges_truncated = True
                break
            src = str(row.origin_account_id)
            dst = str(row.destination_account_id)
            needed = (0 if src in nodes else 1) + (0 if dst in nodes else (0 if dst == src else 1))
            if len(nodes) + needed > config.max_nodes:
                nodes_truncated = True
                continue

            meta: dict[str, Any] = {
                "tx_count": int(row.tx_count),
                "total_amount": float(row.total_amount),
                "abs_total_amount": float(row.abs_total_amount),
                "sample_tx_refs": list(row.sample_tx_refs)
                if isinstance(row.sample_tx_refs, list)
                else [],
            }
            if hasattr(row, "transaction_types"):
                meta["transaction_types"] = list(row.transaction_types)
            if hasattr(row, "min_time"):
                meta["min_time"] = None if pd.isna(row.min_time) else str(row.min_time)
                meta["max_time"] = None if pd.isna(row.max_time) else str(row.max_time)

            nodes.add(src)
            nodes.add(dst)
            outgoing.setdefault(src, {})[dst] = meta
            incoming.setdefault(dst, {})[src] = meta
            edge_count += 1

        if edge_count < total_edges and not nodes_truncated:
            edges_truncated = True

        return cls(
            outgoing=outgoing,
            incoming=incoming,
            nodes=nodes,
            edge_count=edge_count,
            nodes_truncated=nodes_truncated,
            edges_truncated=edges_truncated,
        )

    def extract_neighborhood(
        self,
        seed_account_id: str,
        *,
        max_hops: int = 2,
        max_nodes: int = 50,
    ) -> NeighborhoodSubgraph:
        """Run bounded undirected BFS from ``seed_account_id`` for safe investigation."""
        if seed_account_id not in self.nodes:
            return NeighborhoodSubgraph(
                seed_account_id=seed_account_id,
                max_hops=max_hops,
                max_nodes=max_nodes,
                truncated=False,
                nodes=[],
                edges=[],
            )

        visited: dict[str, int] = {seed_account_id: 0}
        queue: deque[str] = deque([seed_account_id])
        truncated = False

        while queue:
            current = queue.popleft()
            depth = visited[current]
            if depth >= max_hops:
                continue
            neighbors = set(self.outgoing.get(current, {}).keys()) | set(
                self.incoming.get(current, {}).keys()
            )
            for nb in sorted(neighbors):
                if nb in visited:
                    continue
                if len(visited) >= max_nodes:
                    truncated = True
                    break
                visited[nb] = depth + 1
                queue.append(nb)
            if truncated:
                break

        node_list = [
            {
                "account_id": acct,
                "hop_distance": hop,
                "in_edge_count": len(self.incoming.get(acct, {})),
                "out_edge_count": len(self.outgoing.get(acct, {})),
            }
            for acct, hop in sorted(visited.items(), key=lambda item: (item[1], item[0]))
        ]
        edge_list: list[dict[str, Any]] = []
        for src in visited:
            for dst, meta in self.outgoing.get(src, {}).items():
                if dst in visited:
                    edge_list.append(
                        {
                            "origin_account_id": src,
                            "destination_account_id": dst,
                            **meta,
                        }
                    )

        return NeighborhoodSubgraph(
            seed_account_id=seed_account_id,
            max_hops=max_hops,
            max_nodes=max_nodes,
            truncated=truncated,
            nodes=node_list,
            edges=edge_list,
        )

