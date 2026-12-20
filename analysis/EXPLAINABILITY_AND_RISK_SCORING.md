# FraudMind Explainable AI & Transparent Risk Scoring (Phase 5)

Phase 5 (`backend/app/explainability/`) combines **honest SHAP attributions**, **evidence-backed graph indicators**, and a **transparent composite triage score** while remaining completely dataset-independent.

## Modules

- `models.py`: `FeatureContribution`, `MLExplanation`, `GraphEvidence`, `RiskScoreBreakdown`, `TransactionInvestigation`.
- `ml_explainer.py`: `MLTransactionExplainer` using `shap.TreeExplainer` (`RandomForestClassifier`, `HistGradientBoostingClassifier`, `IsolationForest` with sign inversion so positive = more anomalous) and `shap.LinearExplainer` (`LogisticRegression`, requiring an explicit `background_df`). Never fabricates explanations when unavailable or unsupported.
- `graph_explainer.py`: `GraphEvidenceLinker` linking Phase 4 `GraphIndicator` objects by account ID and transaction reference, deduplicating overlapping records, and collapsing correlated indicators into independent families (`activity_scale`, `flow_concentration`, `structural_pattern`).
- `risk_scoring.py`: `RiskScoringConfig` and `compute_composite_risk_score()`.
- `investigator.py`: `TransactionInvestigator` service interface and bounded CLI runner saving artifacts under `data/explainability/<dataset>/` (git-ignored).

## Anti-Double-Counting & Scoring Logic

1. **Graph indicator deduplication:**
   - Correlated activity indicators (`high_frequency_transfers`, `unusually_high_volume`, `high_counterparty_connectivity`) share the `activity_scale` family; only the **maximum** score inside each family contributes (never summed).
   - Distinct families combine via noisy-OR: $g = 1 - \prod_f (1 - w_f \cdot s_f)$ using `activity_scale=0.45`, `flow_concentration=0.55`, `structural_pattern=0.75`.
2. **ML + Graph composite triage score (`0–100`):**
   - Default weights: `ml_weight=0.70`, `graph_weight=0.30` (graph weight capped lower to limit overlap with transaction-level amount/volume features).
   - Missing evidence is **never** silently replaced with `0.0`: if one source is unavailable, weights transparently renormalize to the available source only.
   - Triage bands: `low` (`<25`), `moderate` (`25–<50`), `elevated` (`50–<75`), `high` (`>=75`), `unavailable`.

## Important Interpretation Limits

- **Score ≠ Probability:** `combined_risk_score` is an `uncalibrated_composite_heuristic` for investigator prioritization, **not** a fraud probability. `ml_prediction.raw_score`, `ml_prediction.fraud_probability` (`null` unless calibrated), and `graph_evidence.graph_heuristic_score` are always kept strictly separate.
- **SHAP shows association, not causation:** Attributions explain model output relative to its baseline expectation (and reflect dataset artifacts — e.g., on PaySim, models rely heavily on synthetic full-balance-drain signals).
- **No auto-labeling:** Neither SHAP values nor heuristic risk bands declare an account or transaction definitively fraudulent.

## Usage

```bash
cd backend
.venv/bin/python -m app.explainability.investigator \
  --model-dir ../models/paysim/bounded_200k_no_ratio \
  --graph-indicators ../data/graph/paysim/graph_indicators.json \
  --max-rows 50
```

