"""Controlled, read-only intent routing & bounded evidence retrieval over backend services."""

from __future__ import annotations

import re
from typing import Any

from fastapi import HTTPException

from app.ai_assistant.models import EvidenceReference, QueryIntent
from app.services.workspace_service import WorkspaceService

_TX_REF_RE = re.compile(r"\b(row_\d+|[A-Za-z]{1,6}[-_]\d{1,12})\b")
_ACCT_RE = re.compile(r"\b([CM]\d{4,15})\b")


def classify_intent(query: str) -> QueryIntent:
    """Classify investigator query into controlled read-only retrieval intents."""
    q = query.lower()
    if any(k in q for k in ("compare", "versus", " vs ", "difference between")):
        return "compare_transactions"
    if any(k in q for k in ("connected", "linked account", "counterpart", "neighbor", "network", "who is connected")):
        return "connected_accounts"
    if any(k in q for k in ("account", "behaviour", "behavior")) and not any(
        k in q for k in ("why was this transaction", "risk score")
    ):
        return "account_behaviour"
    if any(k in q for k in ("strongest indicator", "top indicator", "main indicator", "top driver", "top feature")):
        return "strongest_indicators"
    if any(k in q for k in ("risk score", "composite score", "what evidence supports", "breakdown")):
        return "risk_score_evidence"
    if any(k in q for k in ("summarize", "summary", "highest-risk", "highest risk", "top alert", "alerts")):
        return "summarize_alerts"
    if any(k in q for k in ("why was", "flagged", "explain this transaction", "shap", "why is")):
        return "explain_transaction_flag"
    return "unsupported"


def _extract_tx_refs(query: str) -> list[str]:
    found: list[str] = []
    for match in _TX_REF_RE.findall(query):
        if match not in found:
            found.append(match)
    return found


def _extract_accounts(query: str) -> list[str]:
    found: list[str] = []
    for match in _ACCT_RE.findall(query):
        if match not in found:
            found.append(match)
    return found


def _compact_tx(record: dict[str, Any]) -> dict[str, Any]:
    """Bounded, compact representation of an investigation record."""
    ex = record.get("ml_explanation") or {}
    gv = record.get("graph_evidence") or {}
    return {
        "transaction_ref": record.get("transaction_ref"),
        "origin_account_id": record.get("origin_account_id"),
        "destination_account_id": record.get("destination_account_id"),
        "ml_prediction": record.get("ml_prediction"),
        "ml_explanation": {
            "available": ex.get("available"),
            "method": ex.get("method"),
            "reason": ex.get("reason"),
            "top_contributions": (ex.get("top_contributions") or [])[:5],
        },
        "graph_evidence": {
            "available": gv.get("available"),
            "graph_heuristic_score": gv.get("graph_heuristic_score"),
            "indicator_count": len(gv.get("indicators") or []),
            "indicators": [
                {
                    "indicator_name": i.get("indicator_name"),
                    "account_id": i.get("account_id"),
                    "indicator_score": i.get("indicator_score"),
                    "explanation": i.get("explanation"),
                }
                for i in (gv.get("indicators") or [])[:5]
            ],
            "reason": gv.get("reason"),
        },
        "risk_score": record.get("risk_score"),
    }


def retrieve_evidence(
    workspace: WorkspaceService,
    dataset_id: str,
    query: str,
    *,
    transaction_ref: str | None = None,
    compare_transaction_ref: str | None = None,
    account_id: str | None = None,
) -> tuple[QueryIntent, dict[str, Any], list[EvidenceReference], list[str]]:
    """Fetch bounded real evidence strictly through existing WorkspaceService methods."""
    intent = classify_intent(query)
    refs: list[EvidenceReference] = []
    warnings: list[str] = []
    evidence: dict[str, Any] = {"dataset_id": dataset_id}

    # Resolve explicit context or inline identifiers safely.
    inline_txs = _extract_tx_refs(query)
    tx_primary = transaction_ref or (inline_txs[0] if inline_txs else None)
    tx_secondary = compare_transaction_ref or (
        inline_txs[1] if len(inline_txs) > 1 else None
    )
    inline_accts = _extract_accounts(query)
    target_acct = account_id or (inline_accts[0] if inline_accts else None)

    try:
        dash = workspace.get_dashboard_summary(dataset_id)
        evidence["dashboard_summary"] = {
            "dataset_name": dash.get("dataset_name"),
            "recommended_mode": dash.get("recommended_mode"),
            "slice_row_count": dash.get("slice_row_count"),
            "total_investigated_rows": dash.get("total_investigated_rows"),
            "ml_model_name": dash.get("ml_model_name"),
            "ml_flagged_count": dash.get("ml_flagged_count"),
            "graph_available": dash.get("graph_available"),
            "graph_indicator_counts": dash.get("graph_indicator_counts"),
            "risk_band_counts": dash.get("risk_band_counts"),
        }
        refs.append(
            EvidenceReference(
                ref_type="dashboard_summary",
                ref_id=dataset_id,
                summary=(
                    f"{dash.get('slice_row_count')} slice rows, "
                    f"{dash.get('total_investigated_rows')} investigated, "
                    f"{dash.get('ml_flagged_count')} ML flagged."
                ),
            )
        )
    except HTTPException as exc:
        return intent, evidence, refs, [f"Dataset analysis unavailable: {exc.detail}"]

    if intent == "unsupported":
        return intent, evidence, refs, [
            "Query did not match a supported read-only investigation intent."
        ]

    # Single or comparative transaction retrieval
    if intent in {
        "explain_transaction_flag",
        "risk_score_evidence",
        "strongest_indicators",
        "connected_accounts",
        "compare_transactions",
    }:
        if not tx_primary:
            # Default to top alert when user asks generically ("this transaction").
            alerts = workspace.get_alerts(dataset_id, limit=2)
            if alerts["items"]:
                tx_primary = alerts["items"][0]["transaction_ref"]
                warnings.append(
                    f"No transaction_ref supplied; referenced top alert '{tx_primary}'."
                )
                if intent == "compare_transactions" and not tx_secondary and len(alerts["items"]) > 1:
                    tx_secondary = alerts["items"][1]["transaction_ref"]
                    warnings.append(
                        f"No second transaction supplied; comparing against '{tx_secondary}'."
                    )

        if tx_primary:
            try:
                rec = workspace.get_single_investigation(dataset_id, tx_primary)
                compact = _compact_tx(rec)
                evidence["primary_transaction"] = compact
                refs.append(
                    EvidenceReference(
                        ref_type="transaction_investigation",
                        ref_id=tx_primary,
                        summary=(
                            f"Composite score={compact['risk_score'].get('combined_risk_score')} "
                            f"({compact['risk_score'].get('risk_band')}), "
                            f"ML flag={(compact['ml_prediction'] or {}).get('predicted_flag')}."
                        ),
                    )
                )
                if not target_acct and compact.get("origin_account_id"):
                    target_acct = compact["origin_account_id"]
            except HTTPException:
                warnings.append(f"Transaction '{tx_primary}' not found in analyzed investigations.")

        if intent == "compare_transactions" and tx_secondary:
            try:
                rec2 = workspace.get_single_investigation(dataset_id, tx_secondary)
                compact2 = _compact_tx(rec2)
                evidence["secondary_transaction"] = compact2
                refs.append(
                    EvidenceReference(
                        ref_type="transaction_investigation",
                        ref_id=tx_secondary,
                        summary=(
                            f"Composite score={compact2['risk_score'].get('combined_risk_score')} "
                            f"({compact2['risk_score'].get('risk_band')}), "
                            f"ML flag={(compact2['ml_prediction'] or {}).get('predicted_flag')}."
                        ),
                    )
                )
            except HTTPException:
                warnings.append(f"Comparison transaction '{tx_secondary}' not found.")

    if intent == "summarize_alerts":
        top_alerts = workspace.get_alerts(dataset_id, limit=5)
        compact_alerts = [_compact_tx(i) for i in top_alerts["items"]]
        evidence["top_alerts"] = compact_alerts
        for a in compact_alerts:
            refs.append(
                EvidenceReference(
                    ref_type="alert",
                    ref_id=str(a["transaction_ref"]),
                    summary=(
                        f"score={a['risk_score'].get('combined_risk_score')}, "
                        f"band={a['risk_score'].get('risk_band')}, "
                        f"graph_hits={a['graph_evidence']['indicator_count']}"
                    ),
                )
            )

    if intent in {"connected_accounts", "account_behaviour"}:
        if target_acct:
            try:
                acct = workspace.investigate_account(
                    dataset_id, target_acct, max_hops=1, max_nodes=20
                )
                nb = acct.get("neighborhood") or {}
                evidence["account_investigation"] = {
                    "account_id": target_acct,
                    "account_features": acct.get("account_features"),
                    "indicators": (acct.get("indicators") or [])[:5],
                    "connected_node_ids": [
                        n["account_id"] for n in (nb.get("nodes") or []) if n["account_id"] != target_acct
                    ][:15],
                    "neighborhood_truncated": nb.get("truncated", False),
                }
                refs.append(
                    EvidenceReference(
                        ref_type="account_graph",
                        ref_id=target_acct,
                        summary=(
                            f"{len((nb.get('nodes') or [])) - 1 if nb.get('nodes') else 0} "
                            f"direct neighbor(s), {len(acct.get('indicators') or [])} indicator(s)."
                        ),
                    )
                )
            except HTTPException as exc:
                warnings.append(f"Graph account investigation unavailable: {exc.detail}")
        else:
            warnings.append("No account_id provided or resolved for graph investigation.")

    return intent, evidence, refs, warnings

