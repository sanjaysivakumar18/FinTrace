"""Explainable, bounded suspicious-pattern detectors producing heuristic graph indicators.

IMPORTANT:
- Indicators do NOT automatically label any account as fraudulent.
- All ``indicator_score`` values are uncalibrated heuristic scores in [0.0, 1.0],
  NEVER fraud probabilities.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.graph_engine.graph_builder import DirectedTransactionGraph
from app.graph_engine.models import ConnectedGroupSummary, GraphConfig, GraphIndicator


def _clamp_score(value: float, reference: float) -> float:
    """Map positive magnitude relative to reference into a bounded heuristic [0.1, 1.0]."""
    if reference <= 0:
        return 0.5
    ratio = value / reference
    return round(float(min(1.0, max(0.1, ratio / (1.0 + ratio)))), 4)


def _sample_refs_for_account(
    graph: DirectedTransactionGraph,
    account_id: str,
    limit: int = 5,
) -> list[str]:
    refs: list[str] = []
    for meta in graph.outgoing.get(account_id, {}).values():
        refs.extend(meta.get("sample_tx_refs", []))
        if len(refs) >= limit:
            return refs[:limit]
    for meta in graph.incoming.get(account_id, {}).values():
        refs.extend(meta.get("sample_tx_refs", []))
        if len(refs) >= limit:
            return refs[:limit]
    return refs[:limit]


def detect_circular_flows(
    graph: DirectedTransactionGraph,
    config: GraphConfig,
) -> list[GraphIndicator]:
    """Bounded-depth iterative DFS detecting simple directed cycles (e.g., A->B->A, A->B->C->A)."""
    if config.max_cycles_found == 0 or not graph.nodes:
        return []

    # Prioritize highest-activity nodes within start-node budget for deterministic runtime.
    ranked_nodes = sorted(
        graph.outgoing.keys(),
        key=lambda n: (-sum(m["tx_count"] for m in graph.outgoing[n].values()), n),
    )[: config.max_cycle_start_nodes]

    seen_cycles: set[tuple[str, ...]] = set()
    indicators: list[GraphIndicator] = []

    for start in ranked_nodes:
        if len(seen_cycles) >= config.max_cycles_found:
            break
        # Iterative stack: (current_node, path_list)
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        while stack and len(seen_cycles) < config.max_cycles_found:
            curr, path = stack.pop()
            if len(path) > config.max_cycle_depth:
                continue
            for nxt in sorted(graph.outgoing.get(curr, {}).keys()):
                if nxt == start and len(path) >= 2:
                    # Canonical rotation to deduplicate equivalent cycles.
                    min_idx = min(range(len(path)), key=lambda i: path[i])
                    canon = tuple(path[min_idx:] + path[:min_idx])
                    if canon not in seen_cycles:
                        seen_cycles.add(canon)
                        refs: list[str] = []
                        cycle_vol = 0.0
                        for i in range(len(canon)):
                            u = canon[i]
                            v = canon[(i + 1) % len(canon)]
                            meta = graph.outgoing[u][v]
                            cycle_vol += float(meta["abs_total_amount"])
                            refs.extend(meta.get("sample_tx_refs", [])[:2])
                        cycle_str = " -> ".join(list(canon) + [canon[0]])
                        indicators.append(
                            GraphIndicator(
                                indicator_name="potential_circular_flow",
                                account_id=canon[0],
                                evidence={
                                    "cycle_length": len(canon),
                                    "cycle_accounts": list(canon),
                                    "cycle_total_volume": round(cycle_vol, 2),
                                },
                                transaction_refs=refs[:6],
                                indicator_score=round(min(1.0, 0.5 + 0.1 * len(canon)), 4),
                                explanation=(
                                    f"Directed transaction cycle detected within bounded depth "
                                    f"{config.max_cycle_depth}: {cycle_str}. "
                                    "Requires manual review; not proof of fraud."
                                ),
                            )
                        )
                elif nxt not in path and len(path) < config.max_cycle_depth:
                    # Restrict exploration to lexicographically >= start to avoid redundant work.
                    if nxt >= start:
                        stack.append((nxt, path + [nxt]))

    return indicators


def detect_unusual_connected_groups(
    graph: DirectedTransactionGraph,
    config: GraphConfig,
) -> tuple[list[ConnectedGroupSummary], list[GraphIndicator]]:
    """Iterative union-find identifying unusually dense/high-volume connected components."""
    parent: dict[str, str] = {n: n for n in graph.nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for src, nbrs in graph.outgoing.items():
        for dst in nbrs:
            union(src, dst)

    comp_nodes: dict[str, list[str]] = {}
    for n in graph.nodes:
        comp_nodes.setdefault(find(n), []).append(n)

    comp_stats: dict[str, dict[str, Any]] = {}
    for src, nbrs in graph.outgoing.items():
        root = find(src)
        st = comp_stats.setdefault(
            root,
            {"edge_count": 0, "tx_count": 0, "total_volume": 0.0, "repeated_edges": 0, "refs": []},
        )
        for meta in nbrs.values():
            st["edge_count"] += 1
            st["tx_count"] += int(meta["tx_count"])
            st["total_volume"] += float(meta["abs_total_amount"])
            if int(meta["tx_count"]) >= config.min_repeat_edge_count:
                st["repeated_edges"] += 1
            if len(st["refs"]) < 6:
                st["refs"].extend(meta.get("sample_tx_refs", [])[:2])

    candidates: list[tuple[float, str, list[str], dict[str, Any]]] = []
    for root, members in comp_nodes.items():
        if len(members) < config.min_group_size:
            continue
        st = comp_stats.get(
            root,
            {"edge_count": 0, "tx_count": 0, "total_volume": 0.0, "repeated_edges": 0, "refs": []},
        )
        # Prioritize groups combining size, repeated interactions, and total volume.
        rank_score = float(len(members) + st["repeated_edges"] * 2 + np.log1p(st["total_volume"]))
        candidates.append((rank_score, root, sorted(members), st))

    candidates.sort(key=lambda item: item[0], reverse=True)
    top = candidates[: config.max_groups_reported]

    groups: list[ConnectedGroupSummary] = []
    indicators: list[GraphIndicator] = []
    for idx, (_, root, members, st) in enumerate(top, start=1):
        gid = f"group_{idx:03d}"
        explanation = (
            f"Connected component {gid} links {len(members)} accounts across "
            f"{st['edge_count']} directed edges ({st['tx_count']} transactions, "
            f"{st['repeated_edges']} repeated edges)."
        )
        groups.append(
            ConnectedGroupSummary(
                group_id=gid,
                node_count=len(members),
                edge_count=int(st["edge_count"]),
                total_tx_count=int(st["tx_count"]),
                total_volume=round(float(st["total_volume"]), 2),
                repeated_edge_count=int(st["repeated_edges"]),
                sample_accounts=members[:10],
                sample_transaction_refs=list(st["refs"])[:6],
                explanation=explanation,
            )
        )
        if idx <= config.max_indicators_per_type and (
            st["repeated_edges"] > 0 or len(members) >= max(config.min_group_size, 4)
        ):
            indicators.append(
                GraphIndicator(
                    indicator_name="unusual_connected_group",
                    account_id=members[0],
                    evidence={
                        "group_id": gid,
                        "node_count": len(members),
                        "edge_count": int(st["edge_count"]),
                        "repeated_edge_count": int(st["repeated_edges"]),
                        "total_volume": round(float(st["total_volume"]), 2),
                    },
                    transaction_refs=list(st["refs"])[:6],
                    indicator_score=_clamp_score(
                        float(len(members) + st["repeated_edges"]), 6.0
                    ),
                    explanation=(
                        f"{explanation} Grouped accounts warrant contextual review; "
                        "not an automatic fraud determination."
                    ),
                )
            )

    return groups, indicators


def detect_suspicious_patterns(
    account_features: pd.DataFrame,
    graph: DirectedTransactionGraph,
    config: GraphConfig,
) -> tuple[list[GraphIndicator], list[ConnectedGroupSummary]]:
    """Run all explainable heuristic graph pattern detectors."""
    indicators: list[GraphIndicator] = []

    if not account_features.empty:
        # 1. High-frequency transfers
        freq_thresh = max(
            float(account_features["tx_frequency"].quantile(config.high_frequency_quantile)),
            float(config.min_repeat_edge_count),
        )
        hf_df = (
            account_features.loc[account_features["tx_frequency"] >= freq_thresh]
            .sort_values("tx_frequency", ascending=False)
            .head(config.max_indicators_per_type)
        )
        for row in hf_df.itertuples(index=False):
            acct = str(row.account_id)
            indicators.append(
                GraphIndicator(
                    indicator_name="high_frequency_transfers",
                    account_id=acct,
                    evidence={
                        "tx_frequency": round(float(row.tx_frequency), 4),
                        "total_degree": int(row.total_degree),
                        "threshold": round(freq_thresh, 4),
                    },
                    transaction_refs=_sample_refs_for_account(graph, acct),
                    indicator_score=_clamp_score(float(row.tx_frequency), freq_thresh),
                    explanation=(
                        f"Account {acct} has elevated transfer frequency "
                        f"({row.tx_frequency:.2f} vs threshold {freq_thresh:.2f})."
                    ),
                )
            )

        # 2. Unusually high transaction volume
        vol_thresh = float(account_features["total_volume"].quantile(config.high_volume_quantile))
        if vol_thresh > 0:
            hv_df = (
                account_features.loc[account_features["total_volume"] >= vol_thresh]
                .sort_values("total_volume", ascending=False)
                .head(config.max_indicators_per_type)
            )
            for row in hv_df.itertuples(index=False):
                acct = str(row.account_id)
                indicators.append(
                    GraphIndicator(
                        indicator_name="unusually_high_volume",
                        account_id=acct,
                        evidence={
                            "total_volume": round(float(row.total_volume), 2),
                            "incoming_total_amount": round(float(row.incoming_total_amount), 2),
                            "outgoing_total_amount": round(float(row.outgoing_total_amount), 2),
                            "threshold": round(vol_thresh, 2),
                        },
                        transaction_refs=_sample_refs_for_account(graph, acct),
                        indicator_score=_clamp_score(float(row.total_volume), vol_thresh),
                        explanation=(
                            f"Account {acct} total flow ({row.total_volume:,.2f}) exceeds "
                            f"quantile threshold ({vol_thresh:,.2f})."
                        ),
                    )
                )

        # 3. High counterparty connectivity
        deg_thresh = max(
            float(
                account_features["total_unique_counterparties"].quantile(
                    config.high_degree_quantile
                )
            ),
            3.0,
        )
        hd_df = (
            account_features.loc[
                account_features["total_unique_counterparties"] >= deg_thresh
            ]
            .sort_values("total_unique_counterparties", ascending=False)
            .head(config.max_indicators_per_type)
        )
        for row in hd_df.itertuples(index=False):
            acct = str(row.account_id)
            indicators.append(
                GraphIndicator(
                    indicator_name="high_counterparty_connectivity",
                    account_id=acct,
                    evidence={
                        "total_unique_counterparties": int(row.total_unique_counterparties),
                        "in_unique_counterparties": int(row.in_unique_counterparties),
                        "out_unique_counterparties": int(row.out_unique_counterparties),
                        "threshold": round(deg_thresh, 2),
                    },
                    transaction_refs=_sample_refs_for_account(graph, acct),
                    indicator_score=_clamp_score(
                        float(row.total_unique_counterparties), deg_thresh
                    ),
                    explanation=(
                        f"Account {acct} connects to {row.total_unique_counterparties} unique "
                        f"counterparties (threshold {deg_thresh:.1f})."
                    ),
                )
            )

        # 4. Concentrated repeated transaction flows
        conc_mask = (
            (account_features["max_edge_repeat_count"] >= config.min_repeat_edge_count)
            & (account_features["top_counterparty_share"] >= config.concentration_ratio_threshold)
            & (account_features["total_volume"] > 0)
        )
        conc_df = (
            account_features.loc[conc_mask]
            .sort_values(["max_edge_repeat_count", "total_volume"], ascending=[False, False])
            .head(config.max_indicators_per_type)
        )
        for row in conc_df.itertuples(index=False):
            acct = str(row.account_id)
            indicators.append(
                GraphIndicator(
                    indicator_name="concentrated_transaction_flow",
                    account_id=acct,
                    evidence={
                        "top_counterparty_share": round(float(row.top_counterparty_share), 4),
                        "max_edge_repeat_count": int(row.max_edge_repeat_count),
                        "total_volume": round(float(row.total_volume), 2),
                    },
                    transaction_refs=_sample_refs_for_account(graph, acct),
                    indicator_score=round(float(min(1.0, row.top_counterparty_share)), 4),
                    explanation=(
                        f"Account {acct} concentrates {row.top_counterparty_share:.1%} of "
                        f"volume with a single counterparty across repeated transfers "
                        f"(max edge count={row.max_edge_repeat_count})."
                    ),
                )
            )

    # 5. Potential circular transaction patterns (bounded-depth DFS)
    indicators.extend(detect_circular_flows(graph, config))

    # 6. Unusual connected account groups (iterative union-find)
    groups, group_indicators = detect_unusual_connected_groups(graph, config)
    indicators.extend(group_indicators)

    return indicators, groups

