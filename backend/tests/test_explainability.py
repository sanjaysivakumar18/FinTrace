"""Synthetic unit tests for Phase 5 Explainable AI and Transparent Risk Scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data_processing.dataset_loader import REQUIRED_RAW_COLUMNS
from app.data_processing.pipeline import run_canonical_pipeline
from app.explainability import (
    GraphEvidence,
    GraphEvidenceLinker,
    MLTransactionExplainer,
    RiskScoringConfig,
    TransactionInvestigator,
    compute_composite_risk_score,
    compute_deduplicated_graph_score,
)
from app.ml_engine.artifacts import load_model_bundle
from app.ml_engine.train import run_training


def _prepare_trained_bundle(tmp_path: Path, mode: str = "supervised") -> tuple[Path, Path]:
    rng = np.random.default_rng(17)
    rows = []
    for step in range(1, 25):
        for i in range(12):
            y = int((i == 0 and step % 2 == 0) or (i == 1 and step >= 20))
            amt = float(rng.uniform(4000, 9000) if y else rng.uniform(20, 180))
            old_o = float(amt if y else rng.uniform(300, 1500))
            rows.append(
                (
                    step,
                    "TRANSFER" if y else "PAYMENT",
                    amt,
                    f"C{step}_{i}",
                    old_o,
                    0.0 if y else old_o - amt,
                    f"D{i % 4}",
                    100.0,
                    100.0 + amt,
                    y,
                    0,
                )
            )
    tmp_path.mkdir(parents=True, exist_ok=True)
    csv_path = tmp_path / "syn.csv"
    pd.DataFrame(rows, columns=list(REQUIRED_RAW_COLUMNS)).to_csv(csv_path, index=False)
    proc_dir = tmp_path / "processed"
    run_canonical_pipeline(raw_path=csv_path, output_dir=proc_dir, adapter_name="paysim")
    manifest = proc_dir / "paysim_manifest.json"
    res = run_training(
        manifest,
        output_root=tmp_path / "models",
        mode=mode,
        rf_n_estimators=15,
        rf_max_depth=5,
        random_state=42,
        run_id=f"run_{mode}",
    )
    return Path(res["run_dir"]), proc_dir / "paysim_features.parquet"


def test_shap_explains_trained_tree_and_unsupervised_models(tmp_path: Path) -> None:
    model_dir, feat_path = _prepare_trained_bundle(tmp_path, mode="supervised")
    bundle = load_model_bundle(model_dir)
    df = pd.read_parquet(feat_path).head(4)

    explainer = MLTransactionExplainer(bundle, background_df=df)
    expls = explainer.explain_batch(df, top_k=4)
    assert len(expls) == 4
    for ex in expls:
        assert ex.available is True
        assert ex.method in {"shap_tree_explainer", "shap_linear_explainer"}
        assert len(ex.top_contributions) == 4
        assert all(
            c.direction in {"increases_risk", "decreases_risk", "neutral"}
            for c in ex.top_contributions
        )

    # Unsupervised IsolationForest SHAP support (must use TreeExplainer)
    unsup_dir, _ = _prepare_trained_bundle(tmp_path / "u", mode="unsupervised")
    unsup_bundle = load_model_bundle(unsup_dir)
    u_expls = MLTransactionExplainer(unsup_bundle).explain_batch(df, top_k=3)
    assert all(e.available is True and e.method == "shap_tree_explainer" for e in u_expls)


def test_graph_deduplication_avoids_double_counting_same_family() -> None:
    same_family = [
        {"indicator_name": "high_frequency_transfers", "account_id": "A", "indicator_score": 0.6},
        {"indicator_name": "unusually_high_volume", "account_id": "A", "indicator_score": 0.6},
        {"indicator_name": "high_counterparty_connectivity", "account_id": "A", "indicator_score": 0.6},
    ]
    single = [same_family[0]]
    score_single, fam_s = compute_deduplicated_graph_score(single)
    score_dup, fam_d = compute_deduplicated_graph_score(same_family)
    # Three correlated activity_scale indicators MUST equal the max single score (no inflation).
    assert score_dup == score_single
    assert fam_d == fam_s

    # Adding an independent family raises score smoothly within [0, 1].
    mixed = same_family + [
        {"indicator_name": "potential_circular_flow", "account_id": "A", "indicator_score": 0.8}
    ]
    score_mixed, fam_m = compute_deduplicated_graph_score(mixed)
    assert score_mixed > score_dup
    assert 0.0 <= score_mixed <= 1.0
    assert set(fam_m.keys()) == {"activity_scale", "structural_pattern"}


def test_risk_scoring_handles_boundaries_and_unavailable_evidence() -> None:
    cfg = RiskScoringConfig(ml_weight=0.7, graph_weight=0.3)

    # Neither source available
    none_res = compute_composite_risk_score(None, GraphEvidence(available=False), cfg)
    assert none_res.available is False
    assert none_res.combined_risk_score is None
    assert none_res.risk_band == "unavailable"

    # ML only (graph unavailable)
    ml_only = compute_composite_risk_score(
        {"raw_score": 0.8, "is_calibrated": False, "fraud_probability": None, "mode": "supervised"},
        GraphEvidence(available=False),
        cfg,
    )
    assert ml_only.weights_used == {"ml": 1.0, "graph": 0.0}
    assert ml_only.combined_risk_score == 80.0
    assert ml_only.risk_band == "high"
    assert ml_only.score_type == "uncalibrated_composite_heuristic"

    # Graph only (ML unavailable)
    g_only = compute_composite_risk_score(
        None, GraphEvidence(available=True, graph_heuristic_score=0.2), cfg
    )
    assert g_only.weights_used == {"ml": 0.0, "graph": 1.0}
    assert g_only.combined_risk_score == 20.0
    assert g_only.risk_band == "low"

    # Both available, clamped to [0, 100]
    both = compute_composite_risk_score(
        {"raw_score": 1.5, "is_calibrated": False, "fraud_probability": None, "mode": "supervised"},
        GraphEvidence(available=True, graph_heuristic_score=1.0),
        cfg,
    )
    assert both.combined_risk_score == 100.0
    assert both.risk_band == "high"


def test_investigator_end_to_end_and_missing_features_error(tmp_path: Path) -> None:
    model_dir, feat_path = _prepare_trained_bundle(tmp_path, mode="supervised")
    bundle = load_model_bundle(model_dir)
    df = pd.read_parquet(feat_path).head(3)
    target_orig = str(df.iloc[0]["origin_account_id"])

    linker = GraphEvidenceLinker(
        [
            {
                "indicator_name": "potential_circular_flow",
                "account_id": target_orig,
                "evidence": {"cycle_length": 3, "cycle_accounts": [target_orig, "B", "C"]},
                "transaction_refs": ["row_0", "row_1"],
                "indicator_score": 0.8,
                "explanation": "Synthetic cycle.",
            }
        ]
    )
    investigator = TransactionInvestigator(
        model_bundle=bundle, graph_linker=linker, background_df=df
    )
    records, _ = investigator.investigate_frame(df, top_k_features=3)
    assert len(records) == 3
    assert len(records[0].graph_evidence.indicators) == 1
    assert "row_0" in records[0].graph_evidence.transaction_refs
    assert "NOT a probability" in records[0].human_readable_explanation
    assert records[0].ml_explanation.available is True

    # Missing required feature must fail fast via FeatureContract
    with pytest.raises(ValueError, match="missing required feature"):
        investigator.investigate_frame(df.drop(columns=["amount"]))

    # Missing ML model & graph file degrades honestly
    empty_inv = TransactionInvestigator(
        model_bundle=None,
        graph_linker=GraphEvidenceLinker.from_json(tmp_path / "missing_graph.json"),
    )
    empty_recs, _ = empty_inv.investigate_frame(df.head(1))
    assert empty_recs[0].ml_explanation.available is False
    assert empty_recs[0].graph_evidence.available is False
    assert empty_recs[0].risk_score.available is False

