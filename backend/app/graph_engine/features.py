"""Vectorized account-level graph feature computation over aggregated directed edges."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_account_graph_features(
    edge_df: pd.DataFrame,
    *,
    time_unit: str = "none",
) -> pd.DataFrame:
    """Compute account-level degree, flow, counterparty, repeat, and connectivity metrics.

    Operates on aggregated ``(origin_account_id, destination_account_id)`` edges so it
    scales cleanly to millions of transactions without building an unbounded graph object.
    """
    if edge_df.empty:
        return pd.DataFrame(
            columns=[
                "account_id",
                "in_degree",
                "out_degree",
                "total_degree",
                "in_unique_counterparties",
                "out_unique_counterparties",
                "total_unique_counterparties",
                "incoming_total_amount",
                "outgoing_total_amount",
                "total_volume",
                "net_flow",
                "in_out_amount_ratio",
                "repeated_in_tx_count",
                "repeated_out_tx_count",
                "max_edge_repeat_count",
                "top_counterparty_share",
                "tx_frequency",
                "connectivity_robust_zscore",
            ]
        )

    out_grp = (
        edge_df.groupby("origin_account_id", sort=False, observed=True)
        .agg(
            out_degree=("tx_count", "sum"),
            out_unique_counterparties=("destination_account_id", "nunique"),
            outgoing_total_amount=("abs_total_amount", "sum"),
            out_max_edge_volume=("abs_total_amount", "max"),
            out_max_edge_repeat=("tx_count", "max"),
            out_repeated_tx=("tx_count", lambda s: int(np.sum(np.maximum(s - 1, 0)))),
        )
        .rename_axis("account_id")
    )

    in_grp = (
        edge_df.groupby("destination_account_id", sort=False, observed=True)
        .agg(
            in_degree=("tx_count", "sum"),
            in_unique_counterparties=("origin_account_id", "nunique"),
            incoming_total_amount=("abs_total_amount", "sum"),
            in_max_edge_volume=("abs_total_amount", "max"),
            in_max_edge_repeat=("tx_count", "max"),
            in_repeated_tx=("tx_count", lambda s: int(np.sum(np.maximum(s - 1, 0)))),
        )
        .rename_axis("account_id")
    )

    accounts = out_grp.join(in_grp, how="outer").fillna(0.0)

    # Track optional active time span for frequency calculation.
    if "min_time" in edge_df.columns and "max_time" in edge_df.columns:
        out_t = (
            edge_df.groupby("origin_account_id", sort=False, observed=True)
            .agg(o_min=("min_time", "min"), o_max=("max_time", "max"))
            .rename_axis("account_id")
        )
        in_t = (
            edge_df.groupby("destination_account_id", sort=False, observed=True)
            .agg(i_min=("min_time", "min"), i_max=("max_time", "max"))
            .rename_axis("account_id")
        )
        t_df = out_t.join(in_t, how="outer")
        first_t = t_df[["o_min", "i_min"]].min(axis=1)
        last_t = t_df[["o_max", "i_max"]].max(axis=1)
        if time_unit == "timestamp":
            span = (last_t - first_t).dt.total_seconds() / 3600.0
        else:
            span = pd.to_numeric(last_t, errors="coerce") - pd.to_numeric(
                first_t, errors="coerce"
            )
        active_span = np.maximum(span.fillna(0.0).to_numpy(dtype=np.float64), 1.0)
    else:
        active_span = np.ones(len(accounts), dtype=np.float64)

    result = pd.DataFrame(index=accounts.index)
    result["in_degree"] = accounts["in_degree"].astype(np.int64)
    result["out_degree"] = accounts["out_degree"].astype(np.int64)
    result["total_degree"] = (result["in_degree"] + result["out_degree"]).astype(np.int64)

    result["in_unique_counterparties"] = accounts["in_unique_counterparties"].astype(np.int64)
    result["out_unique_counterparties"] = accounts["out_unique_counterparties"].astype(np.int64)
    # Upper-bound unique counterparties (exact overlap checked only on bounded subgraphs).
    result["total_unique_counterparties"] = (
        result["in_unique_counterparties"] + result["out_unique_counterparties"]
    ).astype(np.int64)

    result["incoming_total_amount"] = accounts["incoming_total_amount"].astype(np.float64)
    result["outgoing_total_amount"] = accounts["outgoing_total_amount"].astype(np.float64)
    result["total_volume"] = (
        result["incoming_total_amount"] + result["outgoing_total_amount"]
    ).astype(np.float64)
    result["net_flow"] = (
        result["incoming_total_amount"] - result["outgoing_total_amount"]
    ).astype(np.float64)

    in_amt = result["incoming_total_amount"].to_numpy(dtype=np.float64)
    out_amt = result["outgoing_total_amount"].to_numpy(dtype=np.float64)
    result["in_out_amount_ratio"] = np.divide(
        in_amt,
        out_amt,
        out=np.full_like(in_amt, -1.0, dtype=np.float64),
        where=out_amt > 0,
    ).astype(np.float64)

    result["repeated_in_tx_count"] = accounts["in_repeated_tx"].astype(np.int64)
    result["repeated_out_tx_count"] = accounts["out_repeated_tx"].astype(np.int64)
    result["max_edge_repeat_count"] = np.maximum(
        accounts["in_max_edge_repeat"].to_numpy(dtype=np.int64),
        accounts["out_max_edge_repeat"].to_numpy(dtype=np.int64),
    )

    max_single_edge_vol = np.maximum(
        accounts["in_max_edge_volume"].to_numpy(dtype=np.float64),
        accounts["out_max_edge_volume"].to_numpy(dtype=np.float64),
    )
    tot_vol = result["total_volume"].to_numpy(dtype=np.float64)
    result["top_counterparty_share"] = np.where(
        tot_vol > 0, max_single_edge_vol / tot_vol, 0.0
    ).astype(np.float64)

    result["tx_frequency"] = (
        result["total_degree"].to_numpy(dtype=np.float64) / active_span
    ).astype(np.float64)

    # Robust MAD-based unusual connectivity score across unique counterparty count.
    cp = result["total_unique_counterparties"].to_numpy(dtype=np.float64)
    med = float(np.median(cp))
    mad = float(np.median(np.abs(cp - med)))
    scale = 1.4826 * mad if mad > 1e-9 else max(float(np.std(cp)), 1.0)
    result["connectivity_robust_zscore"] = ((cp - med) / scale).astype(np.float64)

    return result.reset_index()

