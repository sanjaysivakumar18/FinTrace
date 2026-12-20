"""Unsupervised anomaly detection pipelines for unlabeled transaction datasets."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml_engine.evaluation import evaluate_unlabeled_scores


class RobustZScoreBaseline:
    """Simple median/MAD anomaly scorer (higher score = more anomalous)."""

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.medians_: np.ndarray | None = None
        self.mads_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: Any = None) -> RobustZScoreBaseline:
        X_imp = self.imputer.fit_transform(X)
        medians = np.median(X_imp, axis=0)
        abs_dev = np.abs(X_imp - medians)
        mads = np.median(abs_dev, axis=0)
        # Avoid zero division on constant binary indicators.
        self.medians_ = medians
        self.mads_ = np.where(mads > 1e-9, 1.4826 * mads, 1.0)
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        if self.medians_ is None or self.mads_ is None:
            raise RuntimeError("RobustZScoreBaseline must be fitted before scoring.")
        X_imp = self.imputer.transform(X)
        z = np.abs((X_imp - self.medians_) / self.mads_)
        return np.max(z, axis=1).astype(np.float64)


def score_unsupervised_model(model: Any, X: np.ndarray) -> np.ndarray:
    """Return uncalibrated anomaly scores where higher values mean more anomalous."""
    if isinstance(model, RobustZScoreBaseline):
        return model.anomaly_score(X)
    # IsolationForest.score_samples returns negative anomaly scores (lower = more anomalous).
    return (-model.score_samples(X)).astype(np.float64)


def build_unsupervised_models(
    *,
    random_state: int = 42,
    n_estimators: int = 100,
    max_samples: int | str = 256,
) -> dict[str, Any]:
    """Construct transparent baseline and IsolationForest anomaly detectors."""
    return {
        "robust_zscore_baseline": RobustZScoreBaseline(),
        "isolation_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=n_estimators,
                        max_samples=max_samples,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_and_compare_unsupervised(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    *,
    random_state: int = 42,
    flag_quantile: float = 0.99,
) -> tuple[str, Any, float, dict[str, Any]]:
    """Fit unsupervised anomaly detectors on train only and compare score diagnostics."""
    effective_max_samples: int | str = (
        min(256, max(1, len(X_train)))
    )
    models = build_unsupervised_models(
        random_state=random_state,
        max_samples=effective_max_samples,
    )
    results: dict[str, Any] = {}

    for name, estimator in models.items():
        t0 = time.perf_counter()
        estimator.fit(X_train)
        fit_seconds = round(time.perf_counter() - t0, 3)

        val_scores = score_unsupervised_model(estimator, X_val)
        test_scores = score_unsupervised_model(estimator, X_test)
        threshold = float(np.quantile(val_scores, flag_quantile))

        results[name] = {
            "fit_seconds": fit_seconds,
            "flag_quantile": flag_quantile,
            "threshold_source": f"validation_p{int(flag_quantile * 100)}",
            "threshold": round(threshold, 6),
            "validation": evaluate_unlabeled_scores(
                "validation", val_scores, threshold=threshold
            ).to_dict(),
            "test": evaluate_unlabeled_scores(
                "test", test_scores, threshold=threshold
            ).to_dict(),
            "is_calibrated": False,
        }

    # Prefer IsolationForest as default unlabeled detector; keep baseline for comparison.
    best_name = "isolation_forest"
    best_model = models[best_name]
    best_threshold = float(results[best_name]["threshold"])
    return best_name, best_model, best_threshold, results

