"""Data models for FraudMind Phase 5 Explainable AI and Transparent Risk Scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

InfluenceDirection = Literal["increases_risk", "decreases_risk", "neutral"]
RiskBand = Literal["low", "moderate", "elevated", "high", "unavailable"]


@dataclass
class FeatureContribution:
    """Single feature's attributed contribution to an ML prediction."""

    feature_name: str
    feature_value: float | None
    contribution: float
    direction: InfluenceDirection
    abs_contribution: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MLExplanation:
    """Honest ML explanation record; never invents contributions when unavailable."""

    available: bool
    method: str
    model_name: str
    base_value: float | None = None
    top_contributions: list[FeatureContribution] = field(default_factory=list)
    reason: str | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphEvidence:
    """Linked graph indicators and references for an investigated transaction."""

    available: bool
    origin_account_id: str | None = None
    destination_account_id: str | None = None
    indicators: list[dict[str, Any]] = field(default_factory=list)
    transaction_refs: list[str] = field(default_factory=list)
    family_scores: dict[str, float] = field(default_factory=dict)
    graph_heuristic_score: float | None = None
    score_type: str = "uncalibrated_heuristic"
    deduplication_note: str = ""
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RiskScoreBreakdown:
    """Transparent composite heuristic risk indicator (explicitly NOT a probability)."""

    available: bool
    combined_risk_score: float | None
    risk_band: RiskBand
    score_type: str = "uncalibrated_composite_heuristic"
    ml_component_score: float | None = None
    graph_component_score: float | None = None
    weights_used: dict[str, float] = field(default_factory=dict)
    available_sources: list[str] = field(default_factory=list)
    double_counting_mitigation: str = ""
    disclaimer: str = (
        "combined_risk_score (0-100) is an uncalibrated composite heuristic indicator "
        "for investigator triage. It is NOT a fraud probability."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TransactionInvestigation:
    """Complete explainable investigation record for one transaction."""

    transaction_ref: str | None
    origin_account_id: str | None
    destination_account_id: str | None
    ml_prediction: dict[str, Any] | None
    ml_explanation: MLExplanation
    graph_evidence: GraphEvidence
    risk_score: RiskScoreBreakdown
    human_readable_explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_ref": self.transaction_ref,
            "origin_account_id": self.origin_account_id,
            "destination_account_id": self.destination_account_id,
            "ml_prediction": self.ml_prediction,
            "ml_explanation": self.ml_explanation.to_dict(),
            "graph_evidence": self.graph_evidence.to_dict(),
            "risk_score": self.risk_score.to_dict(),
            "human_readable_explanation": self.human_readable_explanation,
        }

