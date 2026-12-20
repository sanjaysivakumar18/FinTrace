"""Versioned artifact persistence for trained FraudMind ML model bundles."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from app.ml_engine.evaluation import ScoreCalibrator
from app.ml_engine.feature_contract import FeatureContract


@dataclass
class ModelArtifactBundle:
    """Complete loaded model bundle with its locked FeatureContract & metadata."""

    run_dir: Path
    model_name: str
    mode: str
    model: Any
    calibrator: ScoreCalibrator | None
    threshold: float
    contract: FeatureContract
    run_manifest: dict[str, Any]
    evaluation_report: dict[str, Any]


def save_model_bundle(
    run_dir: str | Path,
    *,
    model_name: str,
    mode: str,
    model: Any,
    calibrator: ScoreCalibrator | None,
    threshold: float,
    contract: FeatureContract,
    evaluation_report: dict[str, Any],
    model_comparison: dict[str, Any],
    run_manifest: dict[str, Any],
) -> Path:
    """Persist trained model, optional calibrator, contract, metrics, and manifest."""
    target = Path(run_dir)
    target.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, target / "model.joblib")
    if calibrator is not None:
        joblib.dump(calibrator, target / "calibrator.joblib")

    contract.save(target / "feature_contract.json")
    (target / "evaluation_report.json").write_text(
        json.dumps(evaluation_report, indent=2), encoding="utf-8"
    )
    (target / "model_comparison.json").write_text(
        json.dumps(model_comparison, indent=2), encoding="utf-8"
    )
    enriched_manifest = {
        **run_manifest,
        "selected_model_name": model_name,
        "training_mode": mode,
        "decision_threshold": round(float(threshold), 6),
        "has_calibrator": calibrator is not None,
    }
    (target / "run_manifest.json").write_text(
        json.dumps(enriched_manifest, indent=2), encoding="utf-8"
    )
    return target


def load_model_bundle(run_dir: str | Path) -> ModelArtifactBundle:
    """Load a previously saved model artifact bundle for inference."""
    target = Path(run_dir)
    if not target.is_dir():
        raise FileNotFoundError(f"Model artifact directory not found: {target}")

    manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
    evaluation = json.loads((target / "evaluation_report.json").read_text(encoding="utf-8"))
    contract = FeatureContract.load(target / "feature_contract.json")
    model = joblib.load(target / "model.joblib")

    cal_path = target / "calibrator.joblib"
    calibrator = joblib.load(cal_path) if cal_path.is_file() else None

    return ModelArtifactBundle(
        run_dir=target,
        model_name=str(manifest["selected_model_name"]),
        mode=str(manifest["training_mode"]),
        model=model,
        calibrator=calibrator,
        threshold=float(manifest["decision_threshold"]),
        contract=contract,
        run_manifest=manifest,
        evaluation_report=evaluation,
    )

