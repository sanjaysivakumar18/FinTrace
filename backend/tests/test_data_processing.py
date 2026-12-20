"""Unit tests for Phase 2 PaySim data-processing modules using synthetic fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data_processing.data_cleaner import clean_dataset
from app.data_processing.data_validation import validate_dataset
from app.data_processing.dataset_loader import (
    REQUIRED_RAW_COLUMNS,
    DatasetNotFoundError,
    compute_sha256,
    load_processed_parquet,
    load_raw_dataset,
)
from app.data_processing.feature_engineering import (
    EXCLUDED_LEAKAGE_COLUMNS,
    IDENTIFIER_COLUMNS,
    build_feature_matrix,
    engineer_features,
)
from app.data_processing.pipeline import main as pipeline_main
from app.data_processing.pipeline import run_pipeline


def _make_synthetic_df() -> pd.DataFrame:
    """Return a small synthetic PaySim-compatible DataFrame for unit testing."""
    rows = [
        # Same step=1, account C1 appears twice (order matters via source_row_id)
        (1, "PAYMENT", 100.0, "C1", 500.0, 400.0, "M1", 0.0, 0.0, 0, 0),
        (1, "TRANSFER", 200.0, "C1", 400.0, 200.0, "C2", 50.0, 250.0, 0, 0),
        # Step=2, high-value outlier fraud row (must NOT be removed by cleaner)
        (2, "TRANSFER", 9_999_999.0, "C1", 9_999_999.0, 0.0, "C2", 250.0, 10_000_249.0, 1, 1),
        # Step=5, zero-amount row (preserved with flag)
        (5, "CASH_OUT", 0.0, "C3", 10.0, 10.0, "C4", 100.0, 100.0, 0, 0),
    ]
    return pd.DataFrame(rows, columns=list(REQUIRED_RAW_COLUMNS))


def test_load_raw_dataset_missing_file_raises_clear_error(tmp_path: Path) -> None:
    missing_csv = tmp_path / "does_not_exist.csv"
    with pytest.raises(DatasetNotFoundError, match="kaggle.com/datasets/ealaxi/paysim1"):
        load_raw_dataset(missing_csv)


def test_pipeline_cli_exits_clearly_when_dataset_missing(tmp_path: Path) -> None:
    missing_csv = tmp_path / "missing.csv"
    out_dir = tmp_path / "out"

    exit_code = pipeline_main(["--raw-path", str(missing_csv), "--output-dir", str(out_dir)])

    assert exit_code == 2
    assert not out_dir.exists()


def test_eda_script_exits_clearly_when_dataset_missing(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    eda_script = repo_root / "analysis" / "eda.py"
    missing_csv = tmp_path / "missing.csv"
    charts_dir = tmp_path / "charts"
    summary_path = tmp_path / "eda_summary.json"

    result = subprocess.run(
        [
            sys.executable,
            str(eda_script),
            "--raw-path",
            str(missing_csv),
            "--charts-dir",
            str(charts_dir),
            "--summary-path",
            str(summary_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "PaySim dataset not found" in result.stderr
    assert not charts_dir.exists()
    assert not summary_path.exists()


def test_load_raw_dataset_rejects_bad_extension_and_missing_columns(tmp_path: Path) -> None:
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a .csv file"):
        load_raw_dataset(txt_file)

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"step": [1], "amount": [10.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_raw_dataset(bad_csv)


def test_load_raw_dataset_preserves_source_file_checksum(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic.csv"
    _make_synthetic_df().to_csv(csv_path, index=False)
    before_hash = compute_sha256(csv_path)

    loaded = load_raw_dataset(csv_path)
    after_hash = compute_sha256(csv_path)

    assert len(loaded) == 4
    assert list(loaded.columns) == list(REQUIRED_RAW_COLUMNS)
    assert before_hash == after_hash


def test_validate_dataset_detects_quality_issues() -> None:
    df = _make_synthetic_df()
    # Add exact duplicate of row 0
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    # Introduce bad rows: invalid type, negative amount, non-numeric balance, bad label, bad step
    bad = pd.DataFrame(
        [
            (-1, "UNKNOWN", -50.0, "C9", "oops", 0.0, "M2", 10.0, 0.0, 2, 0),
            (3, "PAYMENT", 25.0, "C8", np.nan, 0.0, "M3", 0.0, 0.0, 0, 0),
        ],
        columns=list(REQUIRED_RAW_COLUMNS),
    )
    combined = pd.concat([df, bad], ignore_index=True)

    report = validate_dataset(combined)

    assert report.is_valid is False
    assert report.exact_duplicate_rows == 1
    assert report.invalid_transaction_types == {"UNKNOWN": 1}
    assert report.invalid_step_rows == 1
    assert report.negative_amount_rows == 1
    assert report.zero_amount_rows == 1
    assert report.non_numeric_values["oldbalanceOrg"] == 1
    assert report.invalid_label_values["isFraud"] == 1
    assert report.missing_values["oldbalanceOrg"] == 1
    assert report.merchant_dest_rows == 4
    assert report.merchant_dest_nonzero_balance_rows == 1


def test_validate_dataset_missing_columns() -> None:
    report = validate_dataset(pd.DataFrame({"step": [1, 2]}))
    assert report.is_valid is False
    assert "amount" in report.missing_columns


def test_clean_dataset_preserves_outliers_handles_missing_and_duplicates() -> None:
    df = _make_synthetic_df()
    df.loc[1, "oldbalanceOrg"] = np.nan
    # Duplicate row 0
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    # Invalid row to drop
    invalid = pd.DataFrame(
        [(3, "BAD_TYPE", -5.0, "C9", 0.0, 0.0, "C10", 0.0, 0.0, 0, 0)],
        columns=list(REQUIRED_RAW_COLUMNS),
    )
    raw = pd.concat([df, invalid], ignore_index=True)
    snapshot = raw.copy(deep=True)

    cleaned, summary = clean_dataset(raw)

    # Caller DataFrame was never mutated
    pd.testing.assert_frame_equal(raw, snapshot)

    assert summary.input_rows == 6
    assert summary.dropped_exact_duplicates == 1
    assert summary.dropped_invalid_rows == 1
    assert summary.output_rows == 4
    assert summary.missing_values_filled == {"oldbalanceOrg": 1}
    assert "oldbalanceOrg_was_missing" in cleaned.columns
    assert summary.preserved_zero_amount_rows == 1
    # Extreme high-value fraud row is preserved
    assert (cleaned["amount"] == 9_999_999.0).any()
    assert int(cleaned["isFraud"].sum()) == 1


def test_feature_engineering_is_strictly_causal_and_excludes_leakage() -> None:
    cleaned, _ = clean_dataset(_make_synthetic_df())
    engineered = engineer_features(cleaned)
    X, y = build_feature_matrix(engineered)

    # Strict leakage and identifier exclusion checks
    for forbidden in (*EXCLUDED_LEAKAGE_COLUMNS, *IDENTIFIER_COLUMNS, "source_row_id", "type"):
        assert forbidden not in X.columns
    assert len(X) == len(y) == 4

    # Check strictly past account history for C1 across step=1 (row 0, row 1) and step=2 (row 2)
    c1 = engineered.loc[engineered["nameOrig"] == "C1"].reset_index(drop=True)
    assert c1["orig_prior_tx_count"].tolist() == [0, 1, 2]
    assert c1["orig_prior_total_amount"].tolist() == [0.0, 100.0, 300.0]
    assert c1["orig_has_prior_tx"].tolist() == [0, 1, 1]
    assert c1["orig_hours_since_prev_tx"].tolist() == [-1.0, 0.0, 1.0]
    assert c1["orig_same_step_as_prev"].tolist() == [0, 1, 0]

    # Verify strict causality: altering a future row's amount cannot affect earlier rows
    mutated = cleaned.copy()
    mutated.loc[mutated["step"] == 2, "amount"] = 123_456_789.0
    re_engineered = engineer_features(mutated)
    earlier_cols = [
        "orig_prior_tx_count",
        "orig_prior_total_amount",
        "dest_prior_tx_count",
        "dest_prior_total_amount",
    ]
    pd.testing.assert_frame_equal(
        engineered.loc[engineered["step"] == 1, earlier_cols].reset_index(drop=True),
        re_engineered.loc[re_engineered["step"] == 1, earlier_cols].reset_index(drop=True),
    )


def test_pipeline_end_to_end_is_reproducible(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic.csv"
    _make_synthetic_df().to_csv(csv_path, index=False)
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    manifest_a = run_pipeline(raw_path=csv_path, output_dir=out_a)
    manifest_b = run_pipeline(raw_path=csv_path, output_dir=out_b)

    assert manifest_a["raw_dataset_sha256"] == manifest_b["raw_dataset_sha256"]
    assert manifest_a["predictive_feature_columns"] == manifest_b["predictive_feature_columns"]
    assert manifest_a["validation_is_valid"] is True

    features_a = load_processed_parquet(out_a / "paysim_features.parquet")
    features_b = load_processed_parquet(out_b / "paysim_features.parquet")
    pd.testing.assert_frame_equal(features_a, features_b)

    manifest_json = json.loads((out_a / "pipeline_manifest.json").read_text(encoding="utf-8"))
    for leakage_col in EXCLUDED_LEAKAGE_COLUMNS:
        assert leakage_col in manifest_json["excluded_leakage_columns"]
        assert leakage_col not in manifest_json["predictive_feature_columns"]

