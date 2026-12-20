"""Data models for FraudMind Phase 8 Private Local AI Investigation Assistant."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

AnswerSource = Literal[
    "ollama_local",
    "deterministic_evidence_fallback",
    "insufficient_evidence",
    "refused_unsafe_query",
]

QueryIntent = Literal[
    "explain_transaction_flag",
    "connected_accounts",
    "strongest_indicators",
    "account_behaviour",
    "summarize_alerts",
    "compare_transactions",
    "risk_score_evidence",
    "unsupported",
]


@dataclass
class EvidenceReference:
    """Traceable citation pointing to actual retrieved backend evidence."""

    ref_type: str
    ref_id: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AssistantStatus:
    """Live status of the local loopback Ollama runtime."""

    ollama_available: bool
    ollama_base_url: str
    configured_model: str
    installed_models: list[str]
    recommended_model: str = "llama3.2:3b"
    recommended_setup_note: str = (
        "Apple Silicon M4 recommendation: install Ollama locally (brew install ollama), "
        "start it (ollama serve), and pull a lightweight model (~2 GB): "
        "ollama pull llama3.2:3b  (or qwen2.5:3b). Set OLLAMA_MODEL in backend/.env."
    )
    local_only_no_external_ai: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AssistantAnswer:
    """Structured, grounded assistant response with full provenance & disclaimers."""

    query: str
    intent: QueryIntent
    answer: str
    answer_source: AnswerSource
    model_name: str | None
    ollama_available: bool
    evidence_refs: list[EvidenceReference] = field(default_factory=list)
    retrieved_evidence: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    privacy_notice: str = (
        "Processed strictly locally. No transaction data was sent to external LLM APIs."
    )
    score_disclaimer: str = (
        "ML raw scores, calibrated probabilities, graph heuristics, and composite triage "
        "scores (0-100) are distinct signals. No pattern or score confirms fraud."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "intent": self.intent,
            "answer": self.answer,
            "answer_source": self.answer_source,
            "model_name": self.model_name,
            "ollama_available": self.ollama_available,
            "evidence_refs": [e.to_dict() for e in self.evidence_refs],
            "retrieved_evidence": self.retrieved_evidence,
            "warnings": self.warnings,
            "privacy_notice": self.privacy_notice,
            "score_disclaimer": self.score_disclaimer,
        }

