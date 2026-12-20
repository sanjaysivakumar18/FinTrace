"""Supervised fraud classification baselines, ensembles, and model comparison."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml_engine.evaluation import (
    CalibrationMethod,
    ScoreCalibrator,
    evaluate_supervised_predictions,
    fit_score_calibrator,
    select_threshold_on_validation,
)

SamplingStrategy = Literal["none", "uniform", "keep_all_positives"]


@dataclass
class SamplingDisclosure:
    """Exact record of any bounded training-split subsampling applied."""

    strategy: SamplingStrategy
    original_train_rows: int
    original_train_positives: int
    original_train_prevalence_pct: float
    used_train_rows: int
    used_train_positives: int
    used_train_prevalence_pct: float
    random_state: int
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sample_training_positions(
    y_train: np.ndarray,
    *,
    max_train_rows: int | None = None,
    strategy: SamplingStrategy = "keep_all_positives",
    random_state: int = 42,
) -> tuple[np.ndarray, SamplingDisclosure]:
    """Return deterministic integer positions inside the training split with full disclosure."""
    n = int(len(y_train))
    pos_total = int(np.sum(y_train == 1))
    orig_prev = round((pos_total / n * 100.0) if n else 0.0, 6)

    if max_train_rows is None or n <= max_train_rows or strategy == "none":
        positions = np.arange(n, dtype=np.int64)
        return positions, SamplingDisclosure(
            strategy="none",
            original_train_rows=n,
            original_train_positives=pos_total,
            original_train_prevalence_pct=orig_prev,
            used_train_rows=n,
            used_train_positives=pos_total,
            used_train_prevalence_pct=orig_prev,
            random_state=random_state,
            note="Full training split used without subsampling.",
        )

    if max_train_rows <= 0:
        raise ValueError("max_train_rows must be positive when provided.")

    rng = np.random.default_rng(random_state)
    if strategy == "uniform":
        positions = np.sort(rng.choice(n, size=max_train_rows, replace=False))
        used_pos = int(np.sum(y_train[positions] == 1))
        used_prev = round((used_pos / len(positions)) * 100.0, 6)
        note = "Uniform random subsample from training split only (preserves class prevalence)."
    elif strategy == "keep_all_positives":
        pos_idx = np.flatnonzero(y_train == 1)
        neg_idx = np.flatnonzero(y_train == 0)
        if len(pos_idx) >= max_train_rows:
            positions = np.sort(rng.choice(pos_idx, size=max_train_rows, replace=False))
            note = (
                "WARNING: Training positives exceeded max_train_rows; sampled positives only. "
                "Increase max_train_rows."
            )
        else:
            neg_budget = max_train_rows - len(pos_idx)
            neg_sample = rng.choice(
                neg_idx, size=min(neg_budget, len(neg_idx)), replace=False
            )
            positions = np.sort(np.concatenate([pos_idx, neg_sample]))
            note = (
                "Retained ALL training fraud positives and deterministically downsampled "
                "training negatives only. Validation and test splits remain completely "
                "untouched at true prevalence."
            )
        used_pos = int(np.sum(y_train[positions] == 1))
        used_prev = round((used_pos / len(positions)) * 100.0, 6)
    else:
        raise ValueError(f"Unsupported sampling strategy: {strategy}")

    return positions, SamplingDisclosure(
        strategy=strategy,
        original_train_rows=n,
        original_train_positives=pos_total,
        original_train_prevalence_pct=orig_prev,
        used_train_rows=int(len(positions)),
        used_train_positives=used_pos,
        used_train_prevalence_pct=used_prev,
        random_state=random_state,
        note=note,
    )


def build_supervised_models(
    *,
    random_state: int = 42,
    rf_n_estimators: int = 100,
    rf_max_depth: int = 14,
    rf_max_samples: float | None = 0.8,
    hgb_max_iter: int = 150,
    hgb_max_depth: int = 8,
) -> dict[str, Pipeline]:
    """Construct leakage-safe sklearn Pipelines (preprocessing fits strictly on train)."""
    return {
        "dummy_most_frequent": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=500,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=rf_n_estimators,
                        max_depth=rf_max_depth,
                        min_samples_leaf=5,
                        max_samples=rf_max_samples,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=hgb_max_iter,
                        max_depth=hgb_max_depth,
                        learning_rate=0.05,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def predict_raw_score(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Return uncalibrated positive-class model scores (NOT guaranteed probabilities)."""
    probs = model.predict_proba(X)
    if probs.shape[1] == 1:
        # Handle single-class dummy predictor safely.
        cls = int(model.classes_[0])
        return np.full(len(X), float(cls), dtype=np.float64)
    return probs[:, 1].astype(np.float64)


def train_and_compare_supervised(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    X_cal: np.ndarray | None = None,
    y_cal: np.ndarray | None = None,
    calibration_source: str | None = None,
    calibration_method: CalibrationMethod = "none",
    threshold_policy: str = "max_f1",
    random_state: int = 42,
    rf_n_estimators: int = 100,
    rf_max_depth: int = 14,
) -> tuple[str, Pipeline, ScoreCalibrator | None, float, dict[str, Any]]:
    """Train baseline + ensemble models, select best by validation PR-AUC, evaluate once on test."""
    if set(np.unique(y_fit)) != {0, 1}:
        raise ValueError("Training split must contain both classes {0, 1}.")

    use_calibration = calibration_method != "none"
    if use_calibration and (X_cal is None or y_cal is None):
        raise ValueError(
            "Dedicated calibration slice (X_cal, y_cal) from training data is required "
            "when calibration_method != 'none'. Never fit calibration on validation/test."
        )

    models = build_supervised_models(
        random_state=random_state,
        rf_n_estimators=rf_n_estimators,
        rf_max_depth=rf_max_depth,
    )
    results: dict[str, Any] = {}
    calibrators: dict[str, ScoreCalibrator | None] = {}
    thresholds: dict[str, float] = {}

    best_name: str | None = None
    best_val_pr_auc = -1.0

    for name, pipeline in models.items():
        t0 = time.perf_counter()
        pipeline.fit(X_fit, y_fit)
        fit_seconds = round(time.perf_counter() - t0, 3)

        val_raw = predict_raw_score(pipeline, X_val)
        test_raw = predict_raw_score(pipeline, X_test)

        calibrator: ScoreCalibrator | None = None
        val_cal_probs: np.ndarray | None = None
        test_cal_probs: np.ndarray | None = None
        calibration_note = (
            "Model scores are UNCALIBRATED (class_weight shifts posterior odds). "
            "Do not treat raw_score as a true fraud probability."
        )

        # Do NOT calibrate the trivial constant dummy classifier.
        if use_calibration and name != "dummy_most_frequent":
            assert X_cal is not None and y_cal is not None
            if set(np.unique(y_cal)) == {0, 1}:
                cal_raw = predict_raw_score(pipeline, X_cal)
                calibrator = fit_score_calibrator(
                    cal_raw,
                    y_cal,
                    method=calibration_method,
                    source=calibration_source or "train_holdout",
                )
                val_cal_probs = calibrator.transform(val_raw)
                test_cal_probs = calibrator.transform(test_raw)
                calibration_note = (
                    f"Calibrated via '{calibration_method}' strictly on {calibrator.source} "
                    "(disjoint from validation and test). Monitor Brier/ECE under prevalence shift."
                )
            else:
                calibration_note = (
                    "Calibration skipped because the dedicated training calibration slice "
                    "did not contain both classes {0, 1}."
                )

        active_val_scores = val_cal_probs if val_cal_probs is not None else val_raw
        threshold = select_threshold_on_validation(
            y_val, active_val_scores, policy=threshold_policy
        )

        val_metrics = evaluate_supervised_predictions(
            "validation",
            y_val,
            val_raw,
            threshold=threshold,
            threshold_policy=threshold_policy,
            calibrated_probs=val_cal_probs,
        )
        test_metrics = evaluate_supervised_predictions(
            "test",
            y_test,
            test_raw,
            threshold=threshold,
            threshold_policy=threshold_policy,
            calibrated_probs=test_cal_probs,
        )

        calibrators[name] = calibrator
        thresholds[name] = threshold
        results[name] = {
            "fit_seconds": fit_seconds,
            "is_calibrated": calibrator is not None,
            "calibration_method": calibrator.method if calibrator else "none",
            "calibration_source": calibrator.source if calibrator else None,
            "calibration_note": calibration_note,
            "validation": val_metrics.to_dict(),
            "test": test_metrics.to_dict(),
        }

        # Select winning non-dummy model strictly by validation PR-AUC.
        if name != "dummy_most_frequent" and val_metrics.pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_metrics.pr_auc
            best_name = name

    assert best_name is not None
    return (
        best_name,
        models[best_name],
        calibrators[best_name],
        thresholds[best_name],
        results,
    )

