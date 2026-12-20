"""Real-data ML model monitoring, prediction distribution, and drift indicators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _numeric_summary(series: pd.Series) -> dict[str, float | None]:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return {"mean": None, "std": None, "p50": None, "p95": None}
    return {
        "mean": round(float(vals.mean()), 4),
        "std": round(float(vals.std(ddof=0)), 4),
        "p50": round(float(vals.quantile(0.50)), 4),
        "p95": round(float(vals.quantile(0.95)), 4),
    }


def compute_model_monitoring(
    *,
    dataset_id: str,
    ds_dir: Path,
    models_root: Path,
    model_registry: dict[str, Any] | None,
    dashboard_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble honest model training history, evaluation, prediction & feature drift stats."""
    features_path = ds_dir / "features.parquet"
    inv_path = ds_dir / "investigations.json"

    # Prediction & risk distribution from real investigations
    inv_items: list[dict[str, Any]] = []
    if inv_path.is_file():
        try:
            inv_items = json.loads(inv_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            inv_items = []

    ml_flagged = 0
    ml_clear = 0
    ml_unavailable = 0
    raw_scores: list[float] = []
    for item in inv_items:
        ml = item.get("ml_prediction")
        if ml is None:
            ml_unavailable += 1
        else:
            if ml.get("predicted_flag") == 1:
                ml_flagged += 1
            else:
                ml_clear += 1
            if ml.get("raw_score") is not None:
                raw_scores.append(float(ml["raw_score"]))

    prediction_distribution = {
        "total_investigated": len(inv_items),
        "flagged_count": ml_flagged,
        "clear_count": ml_clear,
        "unavailable_count": ml_unavailable,
        "mean_raw_score": round(float(np.mean(raw_scores)), 4) if raw_scores else None,
        "max_raw_score": round(float(np.max(raw_scores)), 4) if raw_scores else None,
        "risk_band_counts": (dashboard_summary or {}).get("risk_band_counts") or {},
    }

    reg = model_registry or {}
    model_run_path = reg.get("model_run_path") or (
        None if not (dashboard_summary or {}).get("ml_model_name") else None
    )

    eval_history: list[dict[str, Any]] = []
    model_status = reg.get("status") or (
        "active" if (dashboard_summary or {}).get("ml_model_name") else "unavailable"
    )
    training_history: list[dict[str, Any]] = []
    if reg.get("trained_at_utc"):
        training_history.append(
            {
                "run_path": reg.get("model_run_path"),
                "model_name": reg.get("model_name"),
                "training_mode": reg.get("training_mode"),
                "trained_at_utc": reg.get("trained_at_utc"),
                "feature_count": reg.get("feature_count"),
                "status": reg.get("status"),
            }
        )

    # Load full evaluation report from saved model bundle if available
    ref_parquet_path: Path | None = None
    if model_run_path:
        try:
            mdir = (models_root.resolve() / str(model_run_path)).resolve()
            if not mdir.is_relative_to(models_root.resolve()):
                mdir = None
            eval_file = mdir / "evaluation_report.json" if mdir else None
            manifest_file = mdir / "run_manifest.json" if mdir else None
            if eval_file and eval_file.is_file():
                ev = json.loads(eval_file.read_text(encoding="utf-8"))
                sel = ev.get("selected_model_metrics") or {}
                for split_key in ("validation", "test"):
                    if isinstance(sel.get(split_key), dict):
                        eval_history.append(
                            {"split": split_key, **sel[split_key]}
                        )
            if manifest_file and manifest_file.is_file():
                rm = json.loads(manifest_file.read_text(encoding="utf-8"))
                src_manifest = rm.get("source_manifest_path")
                if src_manifest and Path(src_manifest).is_file():
                    sm = json.loads(Path(src_manifest).read_text(encoding="utf-8"))
                    fp = (sm.get("artifacts") or {}).get("features_parquet")
                    if fp and Path(fp).is_file():
                        ref_parquet_path = Path(fp)
        except Exception:
            pass

    # Feature distribution & drift check (only when both current & reference exist and differ or split)
    feature_summaries: list[dict[str, Any]] = []
    drift_status = "unavailable"
    drift_note = "Insufficient reference baseline to compute feature drift."
    if features_path.is_file():
        cur_df = pd.read_parquet(features_path)
        candidate_cols = [
            c
            for c in ("amount", "log1p_amount", "orig_prior_tx_count", "orig_tx_velocity_24h")
            if c in cur_df.columns
        ]
        # Compare current slice vs earlier half of reference data (or reference parquet)
        ref_df: pd.DataFrame | None = None
        if ref_parquet_path is not None and ref_parquet_path.resolve() != features_path.resolve():
            ref_df = pd.read_parquet(ref_parquet_path)
            drift_note = "Compared current dataset slice against model training reference dataset."
        elif len(cur_df) >= 40:
            mid = len(cur_df) // 2
            ref_df = cur_df.iloc[:mid]
            cur_df = cur_df.iloc[mid:]
            drift_note = "Compared recent half of analyzed slice against earlier baseline half."

        if ref_df is not None and candidate_cols:
            drift_status = "computed"
            for col in candidate_cols:
                if col not in ref_df.columns:
                    continue
                cur_stats = _numeric_summary(cur_df[col])
                ref_stats = _numeric_summary(ref_df[col])
                z_shift: float | None = None
                level = "stable"
                if (
                    cur_stats["mean"] is not None
                    and ref_stats["mean"] is not None
                    and ref_stats["std"] is not None
                ):
                    denom = max(float(ref_stats["std"]), 1e-6)
                    z_shift = round(abs(cur_stats["mean"] - ref_stats["mean"]) / denom, 3)
                    if z_shift >= 1.0:
                        level = "elevated_shift"
                    elif z_shift >= 0.4:
                        level = "moderate_shift"
                feature_summaries.append(
                    {
                        "feature": col,
                        "baseline": ref_stats,
                        "current": cur_stats,
                        "standardized_shift": z_shift,
                        "drift_level": level,
                    }
                )
        elif candidate_cols:
            for col in candidate_cols:
                feature_summaries.append(
                    {
                        "feature": col,
                        "baseline": None,
                        "current": _numeric_summary(cur_df[col]),
                        "standardized_shift": None,
                        "drift_level": "unavailable",
                    }
                )

    return {
        "dataset_id": dataset_id,
        "model_status": model_status,
        "model_name": reg.get("model_name") or (dashboard_summary or {}).get("ml_model_name"),
        "model_version": reg.get("model_run_path"),
        "training_mode": reg.get("training_mode") or (dashboard_summary or {}).get("ml_mode", "unavailable"),
        "trained_at_utc": reg.get("trained_at_utc"),
        "reason": reg.get("reason"),
        "training_history": training_history,
        "evaluation_history": eval_history,
        "prediction_distribution": prediction_distribution,
        "drift_status": drift_status,
        "drift_note": drift_note,
        "feature_drift": feature_summaries,
    }
