"""Honest SHAP-based ML transaction explainer supporting FraudMind model bundles.

Never invents explanations: when SHAP is unavailable or unsupported for an estimator
(or required background data is missing), returns ``MLExplanation(available=False)``
with an explicit reason.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.explainability.models import FeatureContribution, MLExplanation
from app.ml_engine.artifacts import ModelArtifactBundle
from app.ml_engine.feature_contract import to_float32_matrix


def _unwrap_pipeline(model: Any) -> tuple[Any, Any]:
    """Return ``(preprocessor_or_none, final_estimator)`` for sklearn Pipelines."""
    if isinstance(model, Pipeline):
        if len(model.steps) > 1:
            return model[:-1], model.steps[-1][1]
        return None, model.steps[-1][1]
    return None, model


def _extract_positive_class_shap(
    shap_values: Any, expected_value: Any, row_idx: int
) -> tuple[np.ndarray, float | None]:
    """Normalize SHAP output across binary TreeExplainer/LinearExplainer return shapes."""
    if isinstance(shap_values, list):
        # Classic binary SHAP returns [neg_class_2d, pos_class_2d].
        vals = np.asarray(shap_values[1 if len(shap_values) > 1 else 0][row_idx], dtype=np.float64)
        base_raw = expected_value[1] if isinstance(expected_value, (list, np.ndarray)) and len(expected_value) > 1 else expected_value
    else:
        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3:
            # Modern SHAP returns (n_samples, n_features, n_classes).
            cls_idx = 1 if arr.shape[2] > 1 else 0
            vals = arr[row_idx, :, cls_idx]
            if isinstance(expected_value, (list, np.ndarray)) and len(np.ravel(expected_value)) > 1:
                base_raw = float(np.ravel(expected_value)[cls_idx])
            else:
                base_raw = expected_value
        else:
            vals = arr[row_idx]
            base_raw = expected_value

    if isinstance(base_raw, (list, np.ndarray)):
        flat = np.ravel(base_raw)
        base_val: float | None = float(flat[0]) if flat.size > 0 else None
    elif base_raw is None:
        base_val = None
    else:
        base_val = float(base_raw)
    return vals, base_val


class MLTransactionExplainer:
    """Computes SHAP attributions for individual transactions against a locked contract."""

    def __init__(
        self,
        bundle: ModelArtifactBundle | None,
        *,
        background_df: pd.DataFrame | None = None,
        max_background_rows: int = 100,
    ) -> None:
        self.bundle = bundle
        self._preprocessor: Any = None
        self._estimator: Any = None
        self._explainer: Any = None
        self._method: str = "unavailable"
        self._negate_shap: bool = False
        self._unavailable_reason: str | None = None

        if bundle is None:
            self._unavailable_reason = "No trained ML model bundle supplied."
            return

        self._preprocessor, self._estimator = _unwrap_pipeline(bundle.model)

        try:
            import shap
        except Exception as exc:  # pragma: no cover - defensive import fallback
            self._unavailable_reason = f"SHAP library unavailable: {exc}"
            return

        est = self._estimator
        try:
            if isinstance(est, (RandomForestClassifier, HistGradientBoostingClassifier)):
                self._explainer = shap.TreeExplainer(est)
                self._method = "shap_tree_explainer"
            elif isinstance(est, IsolationForest):
                self._explainer = shap.TreeExplainer(est)
                self._method = "shap_tree_explainer"
                # Negate so positive SHAP contribution = more anomalous / higher risk.
                self._negate_shap = True
            elif isinstance(est, LogisticRegression):
                if background_df is None or background_df.empty:
                    self._unavailable_reason = (
                        "LogisticRegression SHAP LinearExplainer requires a representative "
                        "background_df sample; explanation skipped rather than fabricated."
                    )
                    return
                bundle.contract.validate_inference_frame(background_df)
                bg_raw = to_float32_matrix(
                    background_df.head(max_background_rows),
                    bundle.contract.feature_columns,
                )
                bg_proc = (
                    self._preprocessor.transform(bg_raw)
                    if self._preprocessor is not None
                    else bg_raw
                )
                self._explainer = shap.LinearExplainer(est, bg_proc)
                self._method = "shap_linear_explainer"
            else:
                self._unavailable_reason = (
                    f"SHAP explanation not implemented for estimator type "
                    f"'{type(est).__name__}'."
                )
        except Exception as exc:
            self._explainer = None
            self._method = "unavailable"
            self._unavailable_reason = f"Failed to initialize SHAP explainer: {exc}"

    def explain_batch(
        self,
        df: pd.DataFrame,
        *,
        top_k: int = 5,
    ) -> list[MLExplanation]:
        """Return honest MLExplanation objects aligned row-for-row with ``df``."""
        n = len(df)
        if self.bundle is None or self._explainer is None:
            model_name = self.bundle.model_name if self.bundle else "unavailable"
            return [
                MLExplanation(
                    available=False,
                    method="unavailable",
                    model_name=model_name,
                    reason=self._unavailable_reason or "ML explanation unavailable.",
                )
                for _ in range(n)
            ]

        self.bundle.contract.validate_inference_frame(df)
        feature_names = self.bundle.contract.feature_columns
        X_raw = to_float32_matrix(df, feature_names)
        X_proc = (
            self._preprocessor.transform(X_raw)
            if self._preprocessor is not None
            else X_raw
        )

        try:
            shap_out = self._explainer.shap_values(X_proc)
            expected = getattr(self._explainer, "expected_value", None)
        except Exception as exc:
            return [
                MLExplanation(
                    available=False,
                    method="unavailable",
                    model_name=self.bundle.model_name,
                    reason=f"SHAP attribution computation failed: {exc}",
                )
                for _ in range(n)
            ]

        explanations: list[MLExplanation] = []
        note = (
            "SHAP values explain model output relative to its baseline expectation "
            "(association, not causation)."
        )
        if self._negate_shap:
            note += " Signs are inverted for IsolationForest so positive values increase anomaly risk."

        for row_idx in range(n):
            vals, base_val = _extract_positive_class_shap(shap_out, expected, row_idx)
            if self._negate_shap:
                vals = -vals
                if base_val is not None:
                    base_val = -base_val

            ranked_idx = np.argsort(np.abs(vals))[::-1][: max(1, top_k)]
            contribs: list[FeatureContribution] = []
            for f_idx in ranked_idx:
                c = float(vals[f_idx])
                raw_v = X_raw[row_idx, f_idx]
                f_val = None if np.isnan(raw_v) else round(float(raw_v), 6)
                if c > 1e-9:
                    direction = "increases_risk"
                elif c < -1e-9:
                    direction = "decreases_risk"
                else:
                    direction = "neutral"
                contribs.append(
                    FeatureContribution(
                        feature_name=feature_names[f_idx],
                        feature_value=f_val,
                        contribution=round(c, 6),
                        direction=direction,
                        abs_contribution=round(abs(c), 6),
                    )
                )

            explanations.append(
                MLExplanation(
                    available=True,
                    method=self._method,
                    model_name=self.bundle.model_name,
                    base_value=round(base_val, 6) if base_val is not None else None,
                    top_contributions=contribs,
                    note=note,
                )
            )
        return explanations

