"""Unit tests for the Dataset Adaptability Layer using small synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data_processing.adapters.generic import GenericConfigAdapter
from app.data_processing.adapters.paysim import PaySimAdapter
from app.data_processing.adapters.registry import (
    get_adapter,
    list_registered_adapters,
    register_adapter,
)
from app.data_processing.canonical_schema import (
    QUARANTINED_CANONICAL_COLUMNS,
    compute_capabilities,
)
from app.data_processing.data_cleaner import clean_canonical
from app.data_processing.data_validation import validate_canonical
from app.data_processing.dataset_loader import REQUIRED_RAW_COLUMNS, load_tabular_file
from app.data_processing.feature_engineering import (
    build_canonical_feature_matrix,
    engineer_canonical_features,
)
from app.data_processing.mapping_config import DatasetMappingConfig, load_mapping_config
from app.data_processing.pipeline import main as pipeline_main
from app.data_processing.pipeline import run_canonical_pipeline
from app.data_processing.schema_inspector import inspect_dataset_schema


def _write_sample_all_formats(tmp_path: Path) -> dict[str, Path]:
    df = pd.DataFrame(
        {
            "tx_id": ["T1", "T2"],
            "tx_amount": [10.5, 25.0],
            "ccy": ["USD", "USD"],
        }
    )
    paths = {
        "csv": tmp_path / "sample.csv",
        "tsv": tmp_path / "sample.tsv",
        "parquet": tmp_path / "sample.parquet",
        "json": tmp_path / "sample.json",
        "jsonl": tmp_path / "sample.jsonl",
    }
    df.to_csv(paths["csv"], index=False)
    df.to_csv(paths["tsv"], sep="\t", index=False)
    df.to_parquet(paths["parquet"], index=False)
    df.to_json(paths["json"], orient="records")
    df.to_json(paths["jsonl"], orient="records", lines=True)
    return paths


def test_load_tabular_file_supports_all_declared_formats(tmp_path: Path) -> None:
    paths = _write_sample_all_formats(tmp_path)
    for fmt, path in paths.items():
        loaded = load_tabular_file(path)
        assert len(loaded) == 2, f"Failed row count for {fmt}"
        assert set(loaded.columns) == {"tx_id", "tx_amount", "ccy"}
        subset = load_tabular_file(path, nrows=1)
        assert len(subset) == 1

    bad = tmp_path / "unsupported.xml"
    bad.write_text("<root/>", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported dataset format"):
        load_tabular_file(bad)


def test_schema_inspector_never_auto_confirms_and_flags_conflicts() -> None:
    df = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 30.0],
            "amt": [10.0, 20.0, 30.0],
            "is_fraud": [0, 1, 0],
            "Class": [0, 0, 1],
            "sender": ["A", None, "B"],
        }
    )
    report = inspect_dataset_schema(df)

    assert report.requires_explicit_confirmation is True
    assert all(s.status == "suggested_unconfirmed" for s in report.suggested_mappings)
    assert "amount" in report.conflicts_requiring_confirmation
    assert set(report.conflicts_requiring_confirmation["amount"]) == {"amount", "amt"}
    assert "fraud_label" in report.conflicts_requiring_confirmation
    assert set(report.potential_fraud_labels) == {"Class", "is_fraud"}
    sender_profile = next(c for c in report.columns if c.name == "sender")
    assert sender_profile.null_count == 1


def test_mapping_config_requires_confirmation_and_rejects_conflicts(tmp_path: Path) -> None:
    unconfirmed_path = tmp_path / "unconfirmed.json"
    unconfirmed_path.write_text(
        json.dumps(
            {
                "dataset_name": "test",
                "confirmed": False,
                "column_map": {"amount": "amt"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not confirmed"):
        load_mapping_config(unconfirmed_path)

    # Duplicate source column mapped to two canonical fields
    conflict_cfg = DatasetMappingConfig(
        dataset_name="conflict",
        confirmed=True,
        column_map={"amount": "x", "origin_balance_before": "x"},
    )
    with pytest.raises(ValueError, match="Conflicting mapping"):
        conflict_cfg.validate(available_columns=["x"])

    # Overlap between extra features and leakage exclusions
    overlap_cfg = DatasetMappingConfig(
        dataset_name="overlap",
        confirmed=True,
        column_map={"amount": "amt"},
        explicit_extra_features=["score_leak"],
        explicit_leakage_exclusions=["score_leak"],
    )
    with pytest.raises(ValueError, match="cannot appear in both"):
        overlap_cfg.validate(available_columns=["amt", "score_leak"])

    # Unknown canonical target field
    unknown_cfg = DatasetMappingConfig(
        dataset_name="unknown",
        confirmed=True,
        column_map={"amount": "amt", "not_a_field": "foo"},
    )
    with pytest.raises(ValueError, match="Unknown canonical target"):
        unknown_cfg.validate(available_columns=["amt", "foo"])


def test_unlabeled_dataset_supports_anomaly_mode_and_no_y() -> None:
    df = pd.DataFrame(
        {
            "event_ts": ["2026-01-01T10:00:00Z", "2026-01-01T11:30:00Z", "2026-01-02T09:00:00Z"],
            "val": [100.0, 250.0, 120.0],
            "ccy": ["EUR", "EUR", "EUR"],
            "src": ["U1", "U1", "U2"],
            "dst": ["M1", "M2", "M1"],
            "post_bal_leak": [900.0, 650.0, 500.0],
        }
    )
    config = DatasetMappingConfig(
        dataset_name="unlabeled_eur",
        confirmed=True,
        column_map={
            "timestamp": "event_ts",
            "amount": "val",
            "currency": "ccy",
            "origin_account_id": "src",
            "destination_account_id": "dst",
        },
        time_unit="timestamp",
        amount_unit="major_unit",
        default_currency="EUR",
        explicit_leakage_exclusions=["post_bal_leak"],
    )
    ds = GenericConfigAdapter(config).adapt(df)
    report = validate_canonical(ds)
    assert report.is_valid is True
    assert ds.capabilities.has_fraud_label is False
    assert ds.capabilities.can_run_supervised_fraud_detection is False
    assert ds.capabilities.can_run_unlabeled_anomaly_detection is True
    assert ds.capabilities.recommended_mode == "unlabeled_anomaly_detection"
    assert ds.capabilities.default_currency == "EUR"
    assert ds.capabilities.amount_unit == "major_unit"
    assert ds.capabilities.can_run_graph_analysis is True

    cleaned_ds, _ = clean_canonical(ds)
    feat_ds = engineer_canonical_features(cleaned_ds)
    X, y = build_canonical_feature_matrix(feat_ds)

    assert y is None
    assert "quarantined_post_bal_leak" not in X.columns
    assert "origin_account_id" not in X.columns
    assert "currency" not in X.columns
    assert "orig_prior_tx_count" in X.columns
    assert feat_ds.df.loc[feat_ds.df["origin_account_id"] == "U1", "orig_prior_tx_count"].tolist() == [0, 1]


def test_credit_card_like_dataset_without_ids_disables_graph_analysis() -> None:
    df = pd.DataFrame(
        {
            "Time": [0.0, 3600.0, 7200.0],
            "V1": [-1.2, 0.4, -2.5],
            "V2": [0.8, -0.3, 1.9],
            "Amount": [49.99, 120.0, 999.0],
            "Class": [0, 0, 1],
        }
    )
    config = DatasetMappingConfig(
        dataset_name="card_pca_demo",
        confirmed=True,
        column_map={
            "time_step": "Time",
            "amount": "Amount",
            "fraud_label": "Class",
        },
        time_unit="second",
        amount_unit="major_unit",
        default_currency="USD",
        explicit_extra_features=["V1", "V2"],
    )
    ds = GenericConfigAdapter(config).adapt(df)
    assert ds.capabilities.can_run_graph_analysis is False
    assert ds.capabilities.origin_account_coverage == 0.0
    assert ds.capabilities.destination_account_coverage == 0.0
    assert ds.capabilities.can_run_supervised_fraud_detection is True
    assert ds.capabilities.recommended_mode == "supervised_fraud_detection"

    cleaned_ds, _ = clean_canonical(ds)
    feat_ds = engineer_canonical_features(cleaned_ds)
    X, y = build_canonical_feature_matrix(feat_ds)

    assert y is not None and y.tolist() == [0, 0, 1]
    assert "ext_V1" in X.columns and "ext_V2" in X.columns
    assert "fraud_label" not in X.columns
    assert "orig_prior_tx_count" not in X.columns


def test_graph_eligibility_enforces_50_percent_coverage_threshold() -> None:
    df = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
            "src": ["A", "B", "C", "D", "E"],
            "dst": ["X", "Y", None, None, None],  # 40% coverage -> ineligible
        }
    )
    config_low = DatasetMappingConfig(
        dataset_name="sparse_ids",
        confirmed=True,
        column_map={
            "amount": "amount",
            "origin_account_id": "src",
            "destination_account_id": "dst",
        },
        min_graph_id_coverage=0.50,
    )
    ds_low = GenericConfigAdapter(config_low).adapt(df)
    assert ds_low.capabilities.origin_account_coverage == 1.0
    assert ds_low.capabilities.destination_account_coverage == 0.4
    assert ds_low.capabilities.can_run_graph_analysis is False

    # Valid transactions with missing optional destination IDs are preserved, not dropped.
    cleaned_ds, summary = clean_canonical(ds_low)
    assert summary.output_rows == 5
    assert "destination_account_id_missing" in cleaned_ds.df.columns
    assert int(cleaned_ds.df["destination_account_id_missing"].sum()) == 3

    # Lowering threshold explicitly enables graph eligibility.
    config_ok = DatasetMappingConfig(
        dataset_name="sparse_ids_ok",
        confirmed=True,
        column_map=config_low.column_map,
        min_graph_id_coverage=0.40,
    )
    ds_ok = GenericConfigAdapter(config_ok).adapt(df)
    assert ds_ok.capabilities.can_run_graph_analysis is True


def test_negative_amounts_are_configurable_for_refunds_and_reversals() -> None:
    df = pd.DataFrame({"amt": [100.0, -25.0, 0.0], "kind": ["SALE", "REFUND", "AUTH"]})

    # Disallowed by default
    strict_cfg = DatasetMappingConfig(
        dataset_name="strict_amt",
        confirmed=True,
        column_map={"amount": "amt", "transaction_type": "kind"},
        allow_negative_amount=False,
    )
    strict_ds = GenericConfigAdapter(strict_cfg).adapt(df)
    strict_report = validate_canonical(strict_ds)
    assert strict_report.is_valid is False
    assert strict_report.negative_amount_rows == 1
    strict_cleaned, _ = clean_canonical(strict_ds)
    assert len(strict_cleaned.df) == 2

    # Allowed when refunds/reversals are part of dataset semantics
    refund_cfg = DatasetMappingConfig(
        dataset_name="refund_amt",
        confirmed=True,
        column_map={"amount": "amt", "transaction_type": "kind"},
        allow_negative_amount=True,
    )
    refund_ds = GenericConfigAdapter(refund_cfg).adapt(df)
    refund_report = validate_canonical(refund_ds)
    assert refund_report.is_valid is True
    assert refund_report.negative_amount_rows == 1

    refund_cleaned, summary = clean_canonical(refund_ds)
    assert summary.preserved_negative_amount_rows == 1
    feat_ds = engineer_canonical_features(refund_cleaned)
    X, _ = build_canonical_feature_matrix(feat_ds)
    assert not X["signed_log1p_amount"].isna().any()
    assert (X["signed_log1p_amount"] < 0).any()
    assert int(X["is_negative_amount"].sum()) == 1


def test_profiling_only_mode_when_no_usable_numeric_signal() -> None:
    empty_signal_df = pd.DataFrame({"amount": [np.nan, np.nan]})
    caps = compute_capabilities(
        empty_signal_df,
        dataset_name="empty_signal",
        adapter_name="generic_config",
    )
    assert caps.can_run_profiling is True
    assert caps.can_run_supervised_fraud_detection is False
    assert caps.can_run_unlabeled_anomaly_detection is False
    assert caps.recommended_mode == "profiling_only"


def test_paysim_adapter_isolates_rules_and_quarantines_leakage() -> None:
    raw = pd.DataFrame(
        [
            (1, "PAYMENT", 50.0, "C1", 200.0, 150.0, "M1", 0.0, 0.0, 0, 0),
            (2, "TRANSFER", 100.0, "C1", 150.0, 50.0, "C2", 0.0, 100.0, 1, 1),
        ],
        columns=list(REQUIRED_RAW_COLUMNS),
    )
    adapter = get_adapter("paysim")
    assert isinstance(adapter, PaySimAdapter)
    assert "paysim" in list_registered_adapters()

    ds = adapter.adapt(raw)
    assert ds.capabilities.time_unit == "hour"
    assert ds.capabilities.can_run_graph_analysis is True
    assert ds.capabilities.recommended_mode == "supervised_fraud_detection"
    assert ds.df["destination_account_type"].tolist() == ["merchant", "customer"]

    cleaned_ds, _ = clean_canonical(ds)
    feat_ds = engineer_canonical_features(cleaned_ds)
    X, y = build_canonical_feature_matrix(feat_ds)
    assert y is not None and y.tolist() == [0, 1]
    for q_col in QUARANTINED_CANONICAL_COLUMNS:
        assert q_col not in X.columns
    assert "is_dest_merchant" in X.columns


def test_custom_adapter_registration_and_cli_inspect_and_mapping(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class DummyAdapter(GenericConfigAdapter):
        name = "dummy_test_adapter"

    cfg = DatasetMappingConfig(
        dataset_name="dummy_cli",
        confirmed=True,
        column_map={"amount": "amt", "fraud_label": "lbl"},
        amount_unit="minor_unit",
        default_currency="GBP",
    )
    register_adapter("dummy_test_adapter", lambda: DummyAdapter(cfg))
    assert "dummy_test_adapter" in list_registered_adapters()

    csv_path = tmp_path / "custom.csv"
    pd.DataFrame({"amt": [100, 200], "lbl": [0, 1]}).to_csv(csv_path, index=False)
    mapping_path = tmp_path / "custom_mapping.json"
    mapping_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

    # --inspect-only prints unconfirmed report and exits 0 without writing processed files
    inspect_code = pipeline_main(["--raw-path", str(csv_path), "--inspect-only"])
    assert inspect_code == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["requires_explicit_confirmation"] is True

    # Run canonical pipeline with explicit confirmed JSON mapping
    out_dir = tmp_path / "out"
    manifest = run_canonical_pipeline(
        raw_path=csv_path,
        output_dir=out_dir,
        mapping_config_path=mapping_path,
    )
    assert manifest["pipeline_mode"] == "canonical"
    assert manifest["capabilities"]["default_currency"] == "GBP"
    assert manifest["capabilities"]["amount_unit"] == "minor_unit"
    assert (out_dir / "dummy_cli_cleaned.parquet").is_file()
    assert (out_dir / "dummy_cli_features.parquet").is_file()
    assert (out_dir / "dummy_cli_manifest.json").is_file()

