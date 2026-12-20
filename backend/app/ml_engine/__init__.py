"""FraudMind Phase 3 dataset-independent ML fraud detection engine."""

from app.ml_engine.artifacts import ModelArtifactBundle, load_model_bundle, save_model_bundle
from app.ml_engine.feature_contract import (
    MONOTONIC_TIME_COLUMNS,
    FeatureContract,
    build_feature_contract_from_manifest,
    load_contract_projected_frame,
)
from app.ml_engine.predictor import FraudPredictor, PredictionRecord
from app.ml_engine.splitting import DatasetSplits, SplitStats, split_dataset
from app.ml_engine.train import run_training

__all__ = [
    "DatasetSplits",
    "FeatureContract",
    "FraudPredictor",
    "MONOTONIC_TIME_COLUMNS",
    "ModelArtifactBundle",
    "PredictionRecord",
    "SplitStats",
    "build_feature_contract_from_manifest",
    "load_contract_projected_frame",
    "load_model_bundle",
    "run_training",
    "save_model_bundle",
    "split_dataset",
]
