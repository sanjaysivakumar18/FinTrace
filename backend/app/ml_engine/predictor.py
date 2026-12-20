"""Dataset-independent prediction interface enforcing FeatureContract & score honesty."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.ml_engine.artifacts import ModelArtifactBundle, load_model_bundle
from app.ml_engine.feature_contract import to_float32_matrix
from app.ml_engine.supervised import predict_raw_score
from app.ml_engine.unsupervised import score_unsupervised_model


@dataclass
class PredictionRecord:
    """Structured single-transaction prediction keeping raw score separate from probability."""

    raw_score: float
    is_calibrated: bool
    fraud_probability: float | None
    decision_threshold: float
    predicted_flag: int
    mode: str
    model_name: str
    score_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FraudPredictor:
    """Loads a saved model bundle and scores canonical feature DataFrames safely."""

    def __init__(self, bundle: ModelArtifactBundle) -> None:
        self.bundle = bundle

    @classmethod
    def from_run_dir(cls, run_dir: str | Path) -> FraudPredictor:
        return cls(load_model_bundle(run_dir))

    def predict(
        self,
        df: pd.DataFrame,
        *,
        currency: str | None = None,
        amount_unit: str | None = None,
    ) -> tuple[list[PredictionRecord], list[str]]:
        """Score incoming transactions strictly against the saved FeatureContract."""
        warnings = self.bundle.contract.validate_inference_frame(
            df, currency=currency, amount_unit=amount_unit
        )
        X = to_float32_matrix(df, self.bundle.contract.feature_columns)
        threshold = self.bundle.threshold

        if self.bundle.mode == "supervised":
            raw_scores = predict_raw_score(self.bundle.model, X)
            if self.bundle.calibrator is not None:
                cal_probs = self.bundle.calibrator.transform(raw_scores)
                is_cal = True
                active_scores = cal_probs
                note = (
                    f"Calibrated probability via {self.bundle.calibrator.method} "
                    f"({self.bundle.calibrator.source}). Validate calibration under "
                    "target population prevalence shift."
                )
            else:
                cal_probs = None
                is_cal = False
                active_scores = raw_scores
                note = (
                    "Uncalibrated model score. Do NOT interpret raw_score as a "
                    "fraud probability."
                )
        else:
            raw_scores = score_unsupervised_model(self.bundle.model, X)
            cal_probs = None
            is_cal = False
            active_scores = raw_scores
            note = (
                "Uncalibrated anomaly score (higher = more anomalous). "
                "Do NOT interpret as a fraud probability."
            )

        records: list[PredictionRecord] = []
        for idx in range(len(X)):
            prob_val: float | None = (
                round(float(cal_probs[idx]), 6) if cal_probs is not None else None
            )
            records.append(
                PredictionRecord(
                    raw_score=round(float(raw_scores[idx]), 6),
                    is_calibrated=is_cal,
                    fraud_probability=prob_val,
                    decision_threshold=round(threshold, 6),
                    predicted_flag=int(active_scores[idx] >= threshold),
                    mode=self.bundle.mode,
                    model_name=self.bundle.model_name,
                    score_note=note,
                )
            )
        return records, warnings

