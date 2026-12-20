"""Imbalance-aware evaluation, threshold tuning, and score calibration utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

CalibrationMethod = Literal["none", "sigmoid", "isotonic"]


@dataclass
class ScoreCalibrator:
    """Post-hoc probability calibrator fit strictly on a dedicated calibration slice."""

    method: Literal["sigmoid", "isotonic"]
    source: str
    estimator: Any

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(raw_scores, dtype=np.float64)
        if self.method == "sigmoid":
            probs = self.estimator.predict_proba(scores.reshape(-1, 1))[:, 1]
        else:
            probs = self.estimator.predict(scores)
        return np.clip(probs, 0.0, 1.0)


@dataclass
class SupervisedMetrics:
    """Imbalance-aware binary fraud classification metrics for a single split."""

    split_name: str
    row_count: int
    positive_count: int
    prevalence_pct: float
    always_negative_accuracy_context: float
    threshold: float
    threshold_policy: str
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float | None
    confusion_matrix: dict[str, int]
    precision_at_top_1pct: float
    brier_score: float | None = None
    ece_10_bins: float | None = None
    is_calibrated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UnlabeledMetrics:
    """Descriptive score diagnostics for unlabeled anomaly detection (no fake fraud labels)."""

    split_name: str
    row_count: int
    threshold: float
    flagged_count: int
    flagged_rate_pct: float
    score_min: float
    score_p50: float
    score_p90: float
    score_p95: float
    score_p99: float
    score_max: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(probs, bins) - 1, 0, n_bins - 1)
    total = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(y_true[mask]))
        bin_conf = float(np.mean(probs[mask]))
        ece += (float(np.sum(mask)) / total) * abs(bin_acc - bin_conf)
    return round(ece, 6)


def fit_score_calibrator(
    raw_scores: np.ndarray,
    y_cal: np.ndarray,
    *,
    method: Literal["sigmoid", "isotonic"],
    source: str,
) -> ScoreCalibrator:
    """Fit Platt sigmoid or isotonic calibrator strictly on held-out calibration scores."""
    scores = np.asarray(raw_scores, dtype=np.float64)
    labels = np.asarray(y_cal, dtype=np.int8)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Calibration subset must contain both classes {0, 1}.")

    if method == "sigmoid":
        lr = LogisticRegression(solver="lbfgs")
        lr.fit(scores.reshape(-1, 1), labels)
        return ScoreCalibrator(method="sigmoid", source=source, estimator=lr)

    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(scores, labels)
        return ScoreCalibrator(method="isotonic", source=source, estimator=iso)

    raise ValueError(f"Unsupported calibration method: {method}")


def select_threshold_on_validation(
    y_val: np.ndarray,
    scores_val: np.ndarray,
    *,
    policy: str = "max_f1",
) -> float:
    """Choose classification threshold strictly from validation PR curve (never test)."""
    if set(np.unique(y_val)) != {0, 1}:
        return 0.5
    if np.allclose(scores_val, scores_val[0]):
        return float(scores_val[0]) + 1e-6

    precision, recall, thresholds = precision_recall_curve(y_val, scores_val)
    if len(thresholds) == 0:
        return 0.5

    # Align precision/recall arrays (length len(thresholds) + 1) with thresholds.
    p = precision[:-1]
    r = recall[:-1]
    if policy == "max_f1":
        denom = p + r
        f1 = np.divide(
            2.0 * p * r,
            denom,
            out=np.zeros_like(denom, dtype=np.float64),
            where=denom > 0,
        )
        best_idx = int(np.argmax(f1))
        return float(thresholds[best_idx])

    raise ValueError(f"Unsupported threshold policy: {policy}")


def evaluate_supervised_predictions(
    split_name: str,
    y_true: np.ndarray,
    raw_scores: np.ndarray,
    *,
    threshold: float,
    threshold_policy: str,
    calibrated_probs: np.ndarray | None = None,
) -> SupervisedMetrics:
    """Compute imbalance-aware classification metrics with explicit prevalence context."""
    y = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(raw_scores, dtype=np.float64)
    n = int(len(y))
    pos = int(np.sum(y == 1))
    prevalence = (pos / n) if n else 0.0

    # Use calibrated probabilities for thresholding if supplied; otherwise raw_scores.
    active_scores = calibrated_probs if calibrated_probs is not None else scores
    y_pred = (active_scores >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y, active_scores)) if pos > 0 else 0.0
    roc_auc: float | None = (
        float(roc_auc_score(y, active_scores)) if set(np.unique(y)) == {0, 1} else None
    )

    k = max(1, int(round(n * 0.01)))
    top_k_idx = np.argsort(active_scores)[::-1][:k]
    prec_at_1pct = float(np.mean(y[top_k_idx] == 1)) if n > 0 else 0.0

    brier: float | None = None
    ece: float | None = None
    is_cal = calibrated_probs is not None
    if is_cal:
        brier = round(float(brier_score_loss(y, calibrated_probs)), 6)
        ece = compute_ece(y, calibrated_probs)

    return SupervisedMetrics(
        split_name=split_name,
        row_count=n,
        positive_count=pos,
        prevalence_pct=round(prevalence * 100.0, 6),
        always_negative_accuracy_context=round((1.0 - prevalence) * 100.0, 6),
        threshold=round(float(threshold), 6),
        threshold_policy=threshold_policy,
        precision=round(float(precision_score(y, y_pred, zero_division=0)), 6),
        recall=round(float(recall_score(y, y_pred, zero_division=0)), 6),
        f1=round(float(f1_score(y, y_pred, zero_division=0)), 6),
        pr_auc=round(pr_auc, 6),
        roc_auc=round(roc_auc, 6) if roc_auc is not None else None,
        confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        precision_at_top_1pct=round(prec_at_1pct, 6),
        brier_score=brier,
        ece_10_bins=ece,
        is_calibrated=is_cal,
    )


def evaluate_unlabeled_scores(
    split_name: str,
    anomaly_scores: np.ndarray,
    *,
    threshold: float,
) -> UnlabeledMetrics:
    """Summarize anomaly score distribution without fabricating supervised metrics."""
    scores = np.asarray(anomaly_scores, dtype=np.float64)
    n = int(len(scores))
    flagged = int(np.sum(scores >= threshold)) if n else 0
    return UnlabeledMetrics(
        split_name=split_name,
        row_count=n,
        threshold=round(float(threshold), 6),
        flagged_count=flagged,
        flagged_rate_pct=round((flagged / n * 100.0) if n else 0.0, 6),
        score_min=round(float(np.min(scores)), 6) if n else 0.0,
        score_p50=round(float(np.quantile(scores, 0.50)), 6) if n else 0.0,
        score_p90=round(float(np.quantile(scores, 0.90)), 6) if n else 0.0,
        score_p95=round(float(np.quantile(scores, 0.95)), 6) if n else 0.0,
        score_p99=round(float(np.quantile(scores, 0.99)), 6) if n else 0.0,
        score_max=round(float(np.max(scores)), 6) if n else 0.0,
    )

