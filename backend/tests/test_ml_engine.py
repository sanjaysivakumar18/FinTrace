"""Synthetic unit tests for Phase 3 ML fraud detection engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data_processing.dataset_loader import REQUIRED_RAW_COLUMNS
from app.data_processing.mapping_config import DatasetMappingConfig
from app.data_processing.pipeline import run_canonical_pipeline
from app.ml_engine.artifacts import load_model_bundle
from app.ml_engine.feature_contract import build_feature_contract_from_manifest
from app.ml_engine.predictor import FraudPredictor
from app.ml_engine.splitting import carve_calibration_split, split_dataset
from app.ml_engine.train import run_training


def _make_synthetic_supervised_csv(path: Path, n_steps: int = 30, per_step: int = 12) -> Path:
    rng = np.random.default_rng(7)
    rows = []
    for step in range(1, n_steps + 1):
        for i in range(per_step):
            is_fraud = int((i == 0 and step % 2 == 0) or (i == 1 and step >= n_steps - 4))
            amount = float(rng.uniform(5000, 15000) if is_fraud else rng.uniform(10, 200))
            old_orig = float(amount if is_fraud else rng.uniform(300, 2000))
            new_orig = 0.0 if is_fraud else old_orig - amount
            tx_type = "TRANSFER" if is_fraud else ("PAYMENT" if i % 2 == 0 else "CASH_IN")
            rows.append(
                (
                    step,
                    tx_type,
                    amount,
                    f"C{step}_{i}",
                    old_orig,
                    new_orig,
                    f"Cdest_{i % 5}" if is_fraud else f"M{i % 5}",
                    100.0,
                    100.0 + amount,
                    is_fraud,
                    0,
                )
            )
    pd.DataFrame(rows, columns=list(REQUIRED_RAW_COLUMNS)).to_csv(path, index=False)
    return path


def _make_synthetic_unlabeled_card_csv(path: Path, n_rows: int = 180) -> Path:
    rng = np.random.default_rng(11)
    times = np.repeat(np.arange(1, 31, dtype=float) * 3600.0, n_rows // 30)
    amounts = rng.normal(loc=80.0, scale=25.0, size=n_rows)
    # Include legitimate negative refund adjustments
    amounts[::15] = -20.0
    # Inject a few extreme numeric anomalies
    amounts[-5:] = 5000.0
    df = pd.DataFrame(
        {
            "elapsed_sec": times,
            "amt": amounts,
            "f1": rng.normal(0.0, 1.0, size=n_rows),
            "f2": rng.normal(0.0, 1.0, size=n_rows),
        }
    )
    df.loc[n_rows - 5 :, "f1"] = 12.0
    df.to_csv(path, index=False)
    return path


def _prepare_paysim_manifest(tmp_path: Path) -> Path:
    csv_path = _make_synthetic_supervised_csv(tmp_path / "syn_paysim.csv")
    out_dir = tmp_path / "processed"
    run_canonical_pipeline(raw_path=csv_path, output_dir=out_dir, adapter_name="paysim")
    return out_dir / "paysim_manifest.json"


def _prepare_unlabeled_manifest(tmp_path: Path) -> Path:
    csv_path = _make_synthetic_unlabeled_card_csv(tmp_path / "syn_card.csv")
    mapping_path = tmp_path / "card_mapping.json"
    cfg = DatasetMappingConfig(
        dataset_name="card_unlabeled",
        confirmed=True,
        column_map={"time_step": "elapsed_sec", "amount": "amt"},
        time_unit="second",
        amount_unit="major_unit",
        default_currency="USD",
        allow_negative_amount=True,
        explicit_extra_features=["f1", "f2"],
    )
    mapping_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    out_dir = tmp_path / "processed_card"
    run_canonical_pipeline(
        raw_path=csv_path, output_dir=out_dir, mapping_config_path=mapping_path
    )
    return out_dir / "card_unlabeled_manifest.json"


def test_feature_contract_excludes_leakage_monotonic_and_same_time_history(
    tmp_path: Path,
) -> None:
    manifest_path = _prepare_paysim_manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    contract_strict = build_feature_contract_from_manifest(
        manifest,
        manifest_path=manifest_path,
        exclude_monotonic_time=True,
        exclude_same_time_history=True,
    )
    for forbidden in (
        "fraud_label",
        "rule_flag",
        "post_tx_origin_balance",
        "post_tx_destination_balance",
        "origin_account_id",
        "destination_account_id",
        "source_row_id",
        "time_step",
        "day_index",
        "orig_prior_tx_count",
        "dest_prior_tx_count",
        "dest_same_time_as_prev",
    ):
        assert forbidden not in contract_strict.feature_columns

    assert "time_step" in contract_strict.excluded_monotonic_columns
    assert "day_index" in contract_strict.excluded_monotonic_columns
    assert len(contract_strict.excluded_ambiguous_history_columns) > 0

    # Inference guardrails
    sample_df = pd.read_parquet(contract_strict.source_features_parquet).head(3)
    with pytest.raises(ValueError, match="missing required feature"):
        contract_strict.validate_inference_frame(sample_df.drop(columns=["amount"]))
    with pytest.raises(ValueError, match="Amount unit mismatch"):
        contract_strict.validate_inference_frame(sample_df, amount_unit="minor_unit")


def test_temporal_split_is_atomic_disjoint_and_warns_on_shift() -> None:
    rows = []
    for step in range(1, 21):
        for i in range(10):
            # Concentrated fraud late in timeline to trigger prevalence-shift warning
            y = 1 if (step >= 18 and i < 5) or (step == 2 and i == 0) else 0
            rows.append((float(step), y))
    df = pd.DataFrame(rows, columns=["time_step", "fraud_label"])

    splits = split_dataset(df, time_column="time_step", target_column="fraud_label")
    assert splits.temporal_split is True
    assert set(splits.train_idx).isdisjoint(splits.val_idx)
    assert set(splits.train_idx).isdisjoint(splits.test_idx)
    assert set(splits.val_idx).isdisjoint(splits.test_idx)

    tr_max = df.iloc[splits.train_idx]["time_step"].max()
    va_min = df.iloc[splits.val_idx]["time_step"].min()
    va_max = df.iloc[splits.val_idx]["time_step"].max()
    te_min = df.iloc[splits.test_idx]["time_step"].min()
    assert tr_max < va_min
    assert va_max < te_min
    assert any("prevalence shift" in w for w in splits.warnings)

    # Calibration carve-out is strictly inside train
    fit_idx, cal_idx, source = carve_calibration_split(
        splits.train_idx, df, time_column="time_step", target_column="fraud_label"
    )
    assert source == "train_chronological_holdout"
    assert set(fit_idx).isdisjoint(cal_idx)
    assert set(cal_idx).isdisjoint(splits.val_idx)
    assert set(cal_idx).isdisjoint(splits.test_idx)


def test_non_temporal_fallback_emits_explicit_warning() -> None:
    df = pd.DataFrame({"amount": np.arange(50, dtype=float), "fraud_label": [0] * 40 + [1] * 10})
    splits = split_dataset(df, time_column=None, target_column="fraud_label")
    assert splits.temporal_split is False
    assert any("Non-temporal fallback" in w for w in splits.warnings)


def test_supervised_training_persistence_and_score_vs_probability(tmp_path: Path) -> None:
    manifest_path = _prepare_paysim_manifest(tmp_path)
    out_root = tmp_path / "models"

    # Uncalibrated run: fraud_probability MUST be None
    res_uncal = run_training(
        manifest_path,
        output_root=out_root,
        mode="supervised",
        calibration_method="none",
        rf_n_estimators=20,
        rf_max_depth=6,
        random_state=42,
        run_id="uncal_run",
    )
    assert res_uncal["training_mode"] == "supervised"
    assert res_uncal["selected_model_name"] != "dummy_most_frequent"
    for m in ("dummy_most_frequent", "logistic_regression", "random_forest", "hist_gradient_boosting"):
        assert m in res_uncal["model_comparison"]
        assert "pr_auc" in res_uncal["model_comparison"][m]["test"]
        assert "confusion_matrix" in res_uncal["model_comparison"][m]["test"]
        assert "prevalence_pct" in res_uncal["model_comparison"][m]["test"]

    bundle = load_model_bundle(res_uncal["run_dir"])
    predictor = FraudPredictor(bundle)
    infer_df = pd.read_parquet(bundle.contract.source_features_parquet).head(5)
    preds, _ = predictor.predict(infer_df)
    assert all(p.is_calibrated is False and p.fraud_probability is None for p in preds)

    # Round-trip reproducibility check
    res_repeat = run_training(
        manifest_path,
        output_root=out_root,
        mode="supervised",
        calibration_method="none",
        rf_n_estimators=20,
        rf_max_depth=6,
        random_state=42,
        run_id="uncal_run_repeat",
    )
    assert (
        res_uncal["evaluation_report"]["selected_model_metrics"]["test"]["pr_auc"]
        == res_repeat["evaluation_report"]["selected_model_metrics"]["test"]["pr_auc"]
    )

    # Calibrated run (sigmoid fit on dedicated chronological train holdout)
    res_cal = run_training(
        manifest_path,
        output_root=out_root,
        mode="supervised",
        calibration_method="sigmoid",
        rf_n_estimators=20,
        rf_max_depth=6,
        random_state=42,
        run_id="cal_run",
    )
    cal_predictor = FraudPredictor.from_run_dir(res_cal["run_dir"])
    if cal_predictor.bundle.calibrator is not None:
        assert cal_predictor.bundle.calibrator.source == "train_chronological_holdout"
        cal_preds, _ = cal_predictor.predict(infer_df)
        assert all(p.is_calibrated is True and p.fraud_probability is not None for p in cal_preds)
        assert res_cal["evaluation_report"]["selected_model_metrics"]["test"]["brier_score"] is not None


def test_unlabeled_non_paysim_dataset_runs_unsupervised_only(tmp_path: Path) -> None:
    manifest_path = _prepare_unlabeled_manifest(tmp_path)
    out_root = tmp_path / "models_unsup"

    # Must refuse supervised training without labels
    with pytest.raises(ValueError, match="lacks a confirmed binary fraud_label"):
        run_training(manifest_path, output_root=out_root, mode="supervised")

    res = run_training(
        manifest_path,
        output_root=out_root,
        mode="auto",
        random_state=42,
        run_id="unsup_run",
    )
    assert res["training_mode"] == "unsupervised"
    assert res["selected_model_name"] == "isolation_forest"
    assert "robust_zscore_baseline" in res["model_comparison"]
    assert "score_p99" in res["evaluation_report"]["selected_model_metrics"]["test"]
    assert "precision" not in res["evaluation_report"]["selected_model_metrics"]["test"]

    predictor = FraudPredictor.from_run_dir(res["run_dir"])
    df = pd.read_parquet(predictor.bundle.contract.source_features_parquet).head(5)
    preds, _ = predictor.predict(df, currency="USD", amount_unit="major_unit")
    assert all(p.fraud_probability is None and p.is_calibrated is False for p in preds)
    with pytest.raises(ValueError, match="Currency mismatch"):
        predictor.predict(df, currency="EUR", amount_unit="major_unit")


def test_bounded_training_sampling_is_explicitly_disclosed(tmp_path: Path) -> None:
    manifest_path = _prepare_paysim_manifest(tmp_path)
    res = run_training(
        manifest_path,
        output_root=tmp_path / "models_sampled",
        mode="supervised",
        max_train_rows=60,
        sampling_strategy="keep_all_positives",
        rf_n_estimators=10,
        rf_max_depth=5,
        random_state=42,
        run_id="bounded_run",
    )
    disclosure = res["run_manifest"]["sampling_disclosure"]
    assert disclosure["strategy"] == "keep_all_positives"
    assert disclosure["used_train_rows"] == 60
    assert disclosure["used_train_rows"] < disclosure["original_train_rows"]

