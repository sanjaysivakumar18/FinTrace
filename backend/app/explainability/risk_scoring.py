"""Transparent, documented composite risk scoring (explicitly NOT a fraud probability)."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.explainability.graph_explainer import DEFAULT_FAMILY_WEIGHTS
from app.explainability.models import GraphEvidence, RiskBand, RiskScoreBreakdown


@dataclass
class RiskScoringConfig:
    """Configurable weights and triage bands for composite heuristic risk scoring."""

    ml_weight: float = 0.70
    graph_weight: float = 0.30
    low_max: float = 25.0
    moderate_max: float = 50.0
    elevated_max: float = 75.0
    family_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_FAMILY_WEIGHTS)
    )

    def validate(self) -> None:
        if self.ml_weight < 0 or self.graph_weight < 0:
            raise ValueError("Weights must be non-negative.")
        if self.ml_weight + self.graph_weight <= 0:
            raise ValueError("At least one weight must be positive.")
        if not (0.0 <= self.low_max < self.moderate_max < self.elevated_max <= 100.0):
            raise ValueError("Risk bands must satisfy 0 <= low < moderate < elevated <= 100.")


def _band_for_score(score: float, cfg: RiskScoringConfig) -> RiskBand:
    if score < cfg.low_max:
        return "low"
    if score < cfg.moderate_max:
        return "moderate"
    if score < cfg.elevated_max:
        return "elevated"
    return "high"


def _normalize_ml_signal_01(ml_prediction: dict | None) -> float | None:
    """Map ML prediction into [0.0, 1.0] without pretending raw scores are probabilities."""
    if not ml_prediction:
        return None
    if ml_prediction.get("is_calibrated") and ml_prediction.get("fraud_probability") is not None:
        return float(min(1.0, max(0.0, float(ml_prediction["fraud_probability"]))))
    raw = ml_prediction.get("raw_score")
    if raw is None:
        return None
    raw_f = float(raw)
    if ml_prediction.get("mode") == "unsupervised":
        # Smoothly map unbounded positive anomaly scores into (0, 1) relative to threshold.
        thresh = max(float(ml_prediction.get("decision_threshold") or 1.0), 1e-6)
        ratio = max(0.0, raw_f / thresh)
        return float(min(1.0, ratio / (1.0 + ratio)))
    return float(min(1.0, max(0.0, raw_f)))


def compute_composite_risk_score(
    ml_prediction: dict | None,
    graph_evidence: GraphEvidence,
    config: RiskScoringConfig | None = None,
) -> RiskScoreBreakdown:
    """Combine available ML and deduplicated graph evidence into a 0-100 triage indicator.

    Never treats missing evidence as zero risk; renormalizes weights transparently across
    available sources only.
    """
    cfg = config or RiskScoringConfig()
    cfg.validate()

    ml_01 = _normalize_ml_signal_01(ml_prediction)
    graph_01 = (
        float(min(1.0, max(0.0, graph_evidence.graph_heuristic_score)))
        if graph_evidence.available and graph_evidence.graph_heuristic_score is not None
        else None
    )

    available_sources: list[str] = []
    if ml_01 is not None:
        available_sources.append("ml")
    if graph_01 is not None:
        available_sources.append("graph")

    if not available_sources:
        return RiskScoreBreakdown(
            available=False,
            combined_risk_score=None,
            risk_band="unavailable",
            available_sources=[],
            double_counting_mitigation="Neither ML nor graph evidence was available.",
        )

    ml_comp = round(ml_01 * 100.0, 2) if ml_01 is not None else None
    graph_comp = round(graph_01 * 100.0, 2) if graph_01 is not None else None

    if ml_comp is not None and graph_comp is not None:
        total_w = cfg.ml_weight + cfg.graph_weight
        w_ml = cfg.ml_weight / total_w
        w_graph = cfg.graph_weight / total_w
        combined = w_ml * ml_comp + w_graph * graph_comp
        weights_used = {"ml": round(w_ml, 4), "graph": round(w_graph, 4)}
        mitigation = (
            "Graph indicators are collapsed by family max + noisy-OR before fusion. "
            "Graph weight is capped below ML weight to limit overlap with transaction-level "
            "volume/frequency features."
        )
    elif ml_comp is not None:
        combined = ml_comp
        weights_used = {"ml": 1.0, "graph": 0.0}
        mitigation = "Graph evidence unavailable; composite score reflects ML component only."
    else:
        assert graph_comp is not None
        combined = graph_comp
        weights_used = {"ml": 0.0, "graph": 1.0}
        mitigation = "ML prediction unavailable; composite score reflects graph heuristic only."

    combined_rounded = round(min(100.0, max(0.0, combined)), 2)
    return RiskScoreBreakdown(
        available=True,
        combined_risk_score=combined_rounded,
        risk_band=_band_for_score(combined_rounded, cfg),
        ml_component_score=ml_comp,
        graph_component_score=graph_comp,
        weights_used=weights_used,
        available_sources=available_sources,
        double_counting_mitigation=mitigation,
    )

