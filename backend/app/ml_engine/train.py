"""Reproducible CLI runner for Phase 3 ML training, comparison, and evaluation."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from app.ml_engine.artifacts import save_model_bundle
from app.ml_engine.evaluation import CalibrationMethod
from app.ml_engine.feature_contract import (
    build_feature_contract_from_manifest,
    load_contract_projected_frame,
    to_float32_matrix,
)
from app.ml_engine.splitting import carve_calibration_split, split_dataset
from app.ml_engine.supervised import (
    SamplingStrategy,
    sample_training_positions,
    train_and_compare_supervised,
)
from app.ml_engine.unsupervised import train_and_compare_unsupervised

TrainingMode = Literal["auto", "supervised", "unsupervised"]

DEFAULT_MODELS_DIR: Final[Path] = Path(__file__).resolve().parents[3] / "models"


def _peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (macOS ru_maxrss is in bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024, 2)


def run_training(
    manifest_path: str | Path,
    *,
    output_root: str | Path = DEFAULT_MODELS_DIR,
    mode: TrainingMode = "auto",
    calibration_method: CalibrationMethod = "none",
    calibration_frac: float = 0.15,
    exclude_monotonic_time: bool = True,
    exclude_same_time_history: bool = True,
    max_train_rows: int | None = None,
    sampling_strategy: SamplingStrategy = "keep_all_positives",
    rf_n_estimators: int = 100,
    rf_max_depth: int = 14,
    random_state: int = 42,
    run_id: str | None = None,
    nrows: int | None = None,
) -> dict[str, Any]:
    """Train, compare, evaluate, and persist ML models from a Phase 2 canonical manifest."""
    t_start = time.perf_counter()
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Canonical manifest not found: {manifest_file}")

    data_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    caps = data_manifest["capabilities"]

    can_sup = bool(caps.get("can_run_supervised_fraud_detection", False))
    can_unsup = bool(caps.get("can_run_unlabeled_anomaly_detection", False))

    if mode == "auto":
        resolved_mode = "supervised" if can_sup else ("unsupervised" if can_unsup else None)
        if resolved_mode is None:
            raise ValueError(
                "Dataset supports profiling_only; neither supervised nor unsupervised "
                "training is applicable."
            )
    elif mode == "supervised":
        if not can_sup:
            raise ValueError(
                "Supervised mode requested, but dataset lacks a confirmed binary "
                "fraud_label with both classes {0, 1}."
            )
        resolved_mode = "supervised"
    else:
        if not can_unsup:
            raise ValueError(
                "Unsupervised mode requested, but dataset lacks usable numeric signals."
            )
        resolved_mode = "unsupervised"

    contract = build_feature_contract_from_manifest(
        data_manifest,
        manifest_path=manifest_file,
        exclude_monotonic_time=exclude_monotonic_time,
        exclude_same_time_history=exclude_same_time_history,
    )

    df = load_contract_projected_frame(contract, nrows=nrows)
    splits = split_dataset(
        df,
        time_column=contract.time_column,
        target_column=contract.target_column if resolved_mode == "supervised" else None,
        random_state=random_state,
    )

    X_val = to_float32_matrix(df.iloc[splits.val_idx], contract.feature_columns)
    X_test = to_float32_matrix(df.iloc[splits.test_idx], contract.feature_columns)

    sampling_disclosure: dict[str, Any] | None = None
    cal_source: str | None = None

    if resolved_mode == "supervised":
        assert contract.target_column is not None
        y_all = df[contract.target_column].to_numpy(dtype=np.int8)
        y_val = y_all[splits.val_idx]
        y_test = y_all[splits.test_idx]

        if calibration_method != "none":
            fit_idx, cal_idx, cal_source = carve_calibration_split(
                splits.train_idx,
                df,
                time_column=contract.time_column,
                target_column=contract.target_column,
                calibration_frac=calibration_frac,
                random_state=random_state,
            )
            X_cal = to_float32_matrix(df.iloc[cal_idx], contract.feature_columns)
            y_cal = y_all[cal_idx]
        else:
            fit_idx = splits.train_idx
            X_cal = None
            y_cal = None

        y_fit_full = y_all[fit_idx]
        sample_pos, disclosure = sample_training_positions(
            y_fit_full,
            max_train_rows=max_train_rows,
            strategy=sampling_strategy,
            random_state=random_state,
        )
        sampling_disclosure = disclosure.to_dict()
        selected_fit_idx = fit_idx[sample_pos]
        X_fit = to_float32_matrix(df.iloc[selected_fit_idx], contract.feature_columns)
        y_fit = y_all[selected_fit_idx]

        best_name, best_model, best_cal, best_threshold, comparison = (
            train_and_compare_supervised(
                X_fit,
                y_fit,
                X_val,
                y_val,
                X_test,
                y_test,
                X_cal=X_cal,
                y_cal=y_cal,
                calibration_source=cal_source,
                calibration_method=calibration_method,
                random_state=random_state,
                rf_n_estimators=rf_n_estimators,
                rf_max_depth=rf_max_depth,
            )
        )
    else:
        train_idx = splits.train_idx
        if max_train_rows is not None and len(train_idx) > max_train_rows:
            rng = np.random.default_rng(random_state)
            chosen = np.sort(rng.choice(len(train_idx), size=max_train_rows, replace=False))
            used_train_idx = train_idx[chosen]
            sampling_disclosure = {
                "strategy": "uniform",
                "original_train_rows": int(len(train_idx)),
                "used_train_rows": int(len(used_train_idx)),
                "random_state": random_state,
                "note": "Uniform deterministic subsample for bounded anomaly fitting.",
            }
        else:
            used_train_idx = train_idx
            sampling_disclosure = {
                "strategy": "none",
                "original_train_rows": int(len(train_idx)),
                "used_train_rows": int(len(used_train_idx)),
                "random_state": random_state,
                "note": "Full training split used.",
            }

        X_fit = to_float32_matrix(df.iloc[used_train_idx], contract.feature_columns)
        best_cal = None
        best_name, best_model, best_threshold, comparison = train_and_compare_unsupervised(
            X_fit, X_val, X_test, random_state=random_state
        )

    total_seconds = round(time.perf_counter() - t_start, 3)
    peak_rss = _peak_rss_mb()

    dataset_slug = "".join(
        ch if ch.isalnum() or ch in {"_", "-"} else "_"
        for ch in contract.dataset_name.lower()
    )
    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(output_root) / dataset_slug / resolved_run_id

    run_manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": resolved_run_id,
        "dataset_name": contract.dataset_name,
        "source_manifest_path": str(manifest_file),
        "temporal_split": splits.temporal_split,
        "split_time_column": splits.time_column,
        "split_stats": {k: v.to_dict() for k, v in splits.stats.items()},
        "split_warnings": splits.warnings,
        "sampling_disclosure": sampling_disclosure,
        "calibration_method": calibration_method,
        "calibration_source": cal_source,
        "exclude_monotonic_time": exclude_monotonic_time,
        "exclude_same_time_history": exclude_same_time_history,
        "random_state": random_state,
        "total_runtime_seconds": total_seconds,
        "peak_rss_mb": peak_rss,
        "feature_count": len(contract.feature_columns),
        "notes": contract.notes,
    }
    eval_report = {
        "dataset_name": contract.dataset_name,
        "training_mode": resolved_mode,
        "selected_model_name": best_name,
        "selected_model_metrics": comparison[best_name],
        "split_stats": run_manifest["split_stats"],
        "split_warnings": splits.warnings,
    }

    saved_dir = save_model_bundle(
        run_dir,
        model_name=best_name,
        mode=resolved_mode,
        model=best_model,
        calibrator=best_cal,
        threshold=best_threshold,
        contract=contract,
        evaluation_report=eval_report,
        model_comparison=comparison,
        run_manifest=run_manifest,
    )
    return {
        "run_dir": str(saved_dir.resolve()),
        "selected_model_name": best_name,
        "training_mode": resolved_mode,
        "total_runtime_seconds": total_seconds,
        "peak_rss_mb": peak_rss,
        "evaluation_report": eval_report,
        "model_comparison": comparison,
        "run_manifest": run_manifest,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate dataset-independent FraudMind ML models."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to Phase 2 canonical *_manifest.json file.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Root directory where versioned model artifacts are stored.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "supervised", "unsupervised"),
        default="auto",
    )
    parser.add_argument(
        "--calibration",
        choices=("none", "sigmoid", "isotonic"),
        default="none",
        help="Optional post-hoc calibration fit strictly on a train holdout slice.",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional deterministic training row cap for memory-bounded runs.",
    )
    parser.add_argument(
        "--sampling-strategy",
        choices=("uniform", "keep_all_positives", "none"),
        default="keep_all_positives",
    )
    parser.add_argument(
        "--include-same-time-history",
        action="store_true",
        help="Opt in to intra-step account history features (use for ablation only).",
    )
    parser.add_argument(
        "--include-monotonic-time",
        action="store_true",
        help="Opt in to raw time_step/day_index features (not recommended).",
    )
    parser.add_argument("--rf-n-estimators", type=int, default=100)
    parser.add_argument("--rf-max-depth", type=int, default=14)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--run-id", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = run_training(
            manifest_path=args.manifest,
            output_root=args.output_root,
            mode=args.mode,
            calibration_method=args.calibration,
            exclude_monotonic_time=not args.include_monotonic_time,
            exclude_same_time_history=not args.include_same_time_history,
            max_train_rows=args.max_train_rows,
            sampling_strategy=args.sampling_strategy,
            rf_n_estimators=args.rf_n_estimators,
            rf_max_depth=args.rf_max_depth,
            random_state=args.random_state,
            run_id=args.run_id,
        )
    except Exception as exc:  # pragma: no cover - defensive CLI reporting
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 3 ML run completed.")
    print(f"  Run dir:        {result['run_dir']}")
    print(f"  Mode:           {result['training_mode']}")
    print(f"  Selected model: {result['selected_model_name']}")
    print(f"  Runtime (s):    {result['total_runtime_seconds']}")
    print(f"  Peak RSS (MiB): {result['peak_rss_mb']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

