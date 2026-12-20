"""Grounded local AI Investigation Assistant orchestrator."""

from __future__ import annotations

import json
from typing import Any

from app.ai_assistant.models import AssistantAnswer, AssistantStatus, QueryIntent
from app.ai_assistant.ollama_client import OllamaLocalClient
from app.ai_assistant.retriever import retrieve_evidence
from app.ai_assistant.safety import (
    build_system_prompt,
    detect_unsafe_query,
    frame_untrusted_evidence,
    sanitize_user_query,
)
from app.services.workspace_service import WorkspaceService


def _format_tx_summary(tx: dict[str, Any]) -> str:
    ref = tx.get("transaction_ref")
    ml = tx.get("ml_prediction") or {}
    ex = tx.get("ml_explanation") or {}
    gv = tx.get("graph_evidence") or {}
    rs = tx.get("risk_score") or {}

    parts = [f"Transaction `{ref}` ({tx.get('origin_account_id') or 'N/A'} → {tx.get('destination_account_id') or 'N/A'}):"]
    if rs.get("available"):
        parts.append(
            f"uncalibrated composite triage score {rs.get('combined_risk_score')}/100 "
            f"({rs.get('risk_band')} band; NOT a probability), weights {rs.get('weights_used')}."
        )
    else:
        parts.append("composite risk score unavailable.")

    if ml:
        prob_str = (
            f"calibrated probability {ml['fraud_probability']:.4f}"
            if ml.get("is_calibrated") and ml.get("fraud_probability") is not None
            else "not calibrated (probability unavailable)"
        )
        parts.append(
            f"ML ({ml.get('model_name')}): flag={ml.get('predicted_flag')}, "
            f"raw_score={ml.get('raw_score')}, {prob_str}."
        )
    else:
        parts.append("ML prediction unavailable.")

    if ex.get("available") and ex.get("top_contributions"):
        top = ", ".join(
            f"{c['feature_name']} ({c['direction']}, {c['contribution']:+.4f})"
            for c in ex["top_contributions"][:4]
        )
        parts.append(f"Top SHAP drivers ({ex.get('method')}): {top}.")
    else:
        parts.append(f"SHAP explanation unavailable ({ex.get('reason') or 'missing'}).")

    if gv.get("available"):
        if gv.get("indicators"):
            names = ", ".join(i["indicator_name"] for i in gv["indicators"])
            parts.append(
                f"Graph evidence: {gv.get('indicator_count')} indicator(s) ({names}), "
                f"deduplicated heuristic score {gv.get('graph_heuristic_score')}."
            )
        else:
            parts.append("Graph evidence checked: no matching indicators.")
    else:
        parts.append(f"Graph evidence unavailable ({gv.get('reason') or 'unsupported'}).")
    return " ".join(parts)


def _deterministic_evidence_answer(
    intent: QueryIntent,
    evidence: dict[str, Any],
    warnings: list[str],
) -> str:
    """Strictly factual summary constructed solely from retrieved backend records."""
    lines: list[str] = []

    if intent == "compare_transactions":
        tx1 = evidence.get("primary_transaction")
        tx2 = evidence.get("secondary_transaction")
        if tx1:
            lines.append(_format_tx_summary(tx1))
        if tx2:
            lines.append(_format_tx_summary(tx2))
        if not tx1 and not tx2:
            lines.append("No matching transactions were found to compare.")

    elif intent == "summarize_alerts":
        dash = evidence.get("dashboard_summary") or {}
        alerts = evidence.get("top_alerts") or []
        ml_summary = (
            f"{dash.get('ml_flagged_count')} ML flagged ({dash.get('ml_model_name')}, {dash.get('ml_mode', 'supervised')})"
            if dash.get("ml_model_name")
            else f"ML analysis unavailable (no compatible trained model); {dash.get('graph_flagged_count', 0)} graph-risk flagged"
        )
        lines.append(
            f"Dataset `{dash.get('dataset_name')}`: {dash.get('slice_row_count')} rows analyzed, "
            f"{dash.get('total_investigated_rows')} investigated, "
            f"{ml_summary}. "
            f"Risk bands: {dash.get('risk_band_counts')}."
        )
        for idx, a in enumerate(alerts, start=1):
            lines.append(
                f"{idx}. `{a.get('transaction_ref')}` — heuristic score "
                f"{(a.get('risk_score') or {}).get('combined_risk_score')}/100 "
                f"({(a.get('risk_score') or {}).get('risk_band')}), "
                f"ML flag={(a.get('ml_prediction') or {}).get('predicted_flag')}, "
                f"graph hits={(a.get('graph_evidence') or {}).get('indicator_count')}."
            )

    elif intent in {"connected_accounts", "account_behaviour"}:
        acct = evidence.get("account_investigation")
        if acct:
            af = acct.get("account_features") or {}
            neighbors = acct.get("connected_node_ids") or []
            lines.append(
                f"Account `{acct['account_id']}`: in_degree={af.get('in_degree')}, "
                f"out_degree={af.get('out_degree')}, "
                f"unique_counterparties={af.get('total_unique_counterparties')}, "
                f"incoming={af.get('incoming_total_amount')}, "
                f"outgoing={af.get('outgoing_total_amount')}, "
                f"tx_frequency={af.get('tx_frequency')}."
            )
            lines.append(
                f"Connected accounts (1-hop sample, truncated={acct.get('neighborhood_truncated')}): "
                f"{', '.join(neighbors) if neighbors else 'none in bounded graph'}."
            )
            inds = acct.get("indicators") or []
            if inds:
                lines.append(
                    "Linked graph indicators: "
                    + "; ".join(f"{i['indicator_name']} ({i['indicator_score']})" for i in inds)
                    + "."
                )
            else:
                lines.append("No heuristic graph indicators linked to this account.")
        else:
            lines.append("Account-level graph evidence is unavailable for this query.")

    elif evidence.get("primary_transaction"):
        lines.append(_format_tx_summary(evidence["primary_transaction"]))
    else:
        lines.append("Insufficient evidence found for this query.")

    if warnings:
        lines.append("Notes: " + " | ".join(warnings))
    lines.append(
        "This is a grounded evidence summary (not a fraud confirmation). Manual review required."
    )
    return "\n\n".join(lines)


class LocalInvestigationAssistant:
    """Privacy-first assistant grounded strictly in existing backend services."""

    def __init__(self, ollama_client: OllamaLocalClient) -> None:
        self.ollama = ollama_client

    def get_status(self) -> AssistantStatus:
        return self.ollama.get_status()

    def answer_query(
        self,
        workspace: WorkspaceService,
        dataset_id: str,
        raw_query: str,
        *,
        transaction_ref: str | None = None,
        compare_transaction_ref: str | None = None,
        account_id: str | None = None,
    ) -> AssistantAnswer:
        query = sanitize_user_query(raw_query)
        status = self.ollama.get_status()

        unsafe_reason = detect_unsafe_query(query)
        if unsafe_reason is not None:
            return AssistantAnswer(
                query=query,
                intent="unsupported",
                answer=(
                    "Request refused by FraudMind safety policy "
                    f"({unsafe_reason}). This assistant only performs controlled, "
                    "read-only local evidence lookups — no arbitrary SQL, shell, "
                    "filesystem, or external data transfers."
                ),
                answer_source="refused_unsafe_query",
                model_name=None,
                ollama_available=status.ollama_available,
                warnings=[f"Blocked unsafe pattern: {unsafe_reason}"],
            )

        intent, evidence, refs, warnings = retrieve_evidence(
            workspace,
            dataset_id,
            query,
            transaction_ref=transaction_ref,
            compare_transaction_ref=compare_transaction_ref,
            account_id=account_id,
        )

        if intent == "unsupported":
            return AssistantAnswer(
                query=query,
                intent=intent,
                answer=(
                    "I can only answer grounded investigation questions about analyzed "
                    "transactions, SHAP explanations, ML scores, account connectivity, "
                    "graph indicators, and alert summaries. Try asking: "
                    "'Why was this transaction flagged?', 'Summarize the highest-risk alerts', "
                    "'Which accounts are connected?', or 'Compare two suspicious transactions'."
                ),
                answer_source="insufficient_evidence",
                model_name=None,
                ollama_available=status.ollama_available,
                evidence_refs=refs,
                retrieved_evidence=evidence,
                warnings=warnings,
            )

        active_model = self.ollama.resolve_model(status)
        if active_model is not None:
            user_prompt = (
                f"Investigator question: {query}\n\n"
                "Retrieved local backend evidence:\n"
                f"{frame_untrusted_evidence(json.dumps(evidence, indent=2, default=str))}"
            )
            try:
                llm_text = self.ollama.chat(
                    model=active_model,
                    system_prompt=build_system_prompt(),
                    user_prompt=user_prompt,
                )
                return AssistantAnswer(
                    query=query,
                    intent=intent,
                    answer=llm_text,
                    answer_source="ollama_local",
                    model_name=active_model,
                    ollama_available=True,
                    evidence_refs=refs,
                    retrieved_evidence=evidence,
                    warnings=warnings,
                )
            except Exception as exc:
                warnings.append(
                    f"Local Ollama call failed ({exc}); returned grounded evidence summary instead."
                )
        else:
            warnings.append(
                "Local Ollama is not running (or configured model not pulled); "
                "returned a deterministic grounded evidence summary without an LLM."
            )

        fallback_text = _deterministic_evidence_answer(intent, evidence, warnings)
        return AssistantAnswer(
            query=query,
            intent=intent,
            answer=fallback_text,
            answer_source="deterministic_evidence_fallback",
            model_name=status.configured_model or None,
            ollama_available=status.ollama_available,
            evidence_refs=refs,
            retrieved_evidence=evidence,
            warnings=warnings,
        )

