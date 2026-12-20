"""Canonical and PaySim-compatible schema, dtype, duplicate, and validity checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Final

import pandas as pd

from app.data_processing.canonical_schema import (
    CANONICAL_NUMERIC_COLUMNS,
    CANONICAL_REQUIRED_COLUMNS,
    CanonicalDataset,
)
from app.data_processing.dataset_loader import (
    PAYSIM_NUMERIC_COLUMNS,
    REQUIRED_RAW_COLUMNS,
)

# Retained for backwards compatibility with Phase 2 PaySim callers/tests.
VALID_TRANSACTION_TYPES: Final[frozenset[str]] = frozenset(
    {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
)


@dataclass
class CanonicalValidationReport:
    """Dataset-independent validation report driven by CanonicalDataset & capabilities."""

    dataset_name: str
    adapter_name: str
    row_count: int
    column_count: int
    missing_required_columns: list[str] = field(default_factory=list)
    missing_values: dict[str, int] = field(default_factory=dict)
    non_numeric_values: dict[str, int] = field(default_factory=dict)
    invalid_timestamp_rows: int = 0
    exact_duplicate_rows: int = 0
    invalid_transaction_types: dict[str, int] = field(default_factory=dict)
    negative_amount_rows: int = 0
    allow_negative_amount: bool = False
    zero_amount_rows: int = 0
    negative_balance_rows: dict[str, int] = field(default_factory=dict)
    invalid_label_values: dict[str, int] = field(default_factory=dict)
    origin_account_coverage: float = 0.0
    destination_account_coverage: float = 0.0
    can_run_graph_analysis: bool = False
    is_valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_canonical(canonical_ds: CanonicalDataset) -> CanonicalValidationReport:
    """Validate any dataset mapped into FraudMind's canonical transaction schema."""
    df = canonical_ds.df
    caps = canonical_ds.capabilities
    report = CanonicalValidationReport(
        dataset_name=caps.dataset_name,
        adapter_name=caps.adapter_name,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        allow_negative_amount=caps.allow_negative_amount,
        origin_account_coverage=caps.origin_account_coverage,
        destination_account_coverage=caps.destination_account_coverage,
        can_run_graph_analysis=caps.can_run_graph_analysis,
    )

    missing_required = [col for col in CANONICAL_REQUIRED_COLUMNS if col not in df.columns]
    if missing_required:
        report.missing_required_columns = missing_required
        report.errors.append(f"Missing required canonical column(s): {missing_required}")
        report.is_valid = False
        return report

    if report.row_count == 0:
        report.warnings.append("Dataset contains 0 rows.")
        return report

    # Missing values across present non-audit columns
    check_cols = [col for col in df.columns if col != "source_row_id"]
    for col in check_cols:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            report.missing_values[col] = null_count
    if report.missing_values:
        report.warnings.append(f"Missing values detected: {report.missing_values}")

    # Numeric validation only for canonical numeric columns actually present
    numeric_series: dict[str, pd.Series] = {}
    for col in CANONICAL_NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        coerced = pd.to_numeric(df[col], errors="coerce")
        invalid_parse_count = int((coerced.isna() & df[col].notna()).sum())
        if invalid_parse_count > 0:
            report.non_numeric_values[col] = invalid_parse_count
            report.errors.append(
                f"Canonical column '{col}' has {invalid_parse_count} non-numeric value(s)."
            )
            report.is_valid = False
        numeric_series[col] = coerced

    # Timestamp validity when mapped
    if "timestamp" in df.columns:
        parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        bad_ts = int((parsed_ts.isna() & df["timestamp"].notna()).sum())
        report.invalid_timestamp_rows = bad_ts
        if bad_ts > 0:
            report.errors.append(
                f"Canonical column 'timestamp' has {bad_ts} unparseable value(s)."
            )
            report.is_valid = False

    # Exact duplicate detection excluding source_row_id
    report.exact_duplicate_rows = int(df.duplicated(subset=check_cols).sum())
    if report.exact_duplicate_rows > 0:
        report.warnings.append(
            f"Detected {report.exact_duplicate_rows} exact duplicate row(s)."
        )

    # Adapter-defined allowed transaction types (never globally hardcoded to PaySim)
    if "transaction_type" in df.columns and canonical_ds.allowed_transaction_types:
        normalized = df["transaction_type"].astype("string").str.strip().str.upper()
        invalid_mask = normalized.notna() & ~normalized.isin(
            canonical_ds.allowed_transaction_types
        )
        if invalid_mask.any():
            counts = normalized[invalid_mask].value_counts().to_dict()
            report.invalid_transaction_types = {str(k): int(v) for k, v in counts.items()}
            report.errors.append(
                f"Invalid transaction_type values for adapter '{caps.adapter_name}': "
                f"{report.invalid_transaction_types}"
            )
            report.is_valid = False

    # Amount checks respecting configurable negative-amount policy (refunds/reversals)
    amount = numeric_series["amount"]
    report.negative_amount_rows = int((amount.notna() & (amount < 0)).sum())
    report.zero_amount_rows = int((amount.notna() & (amount == 0)).sum())
    if report.negative_amount_rows > 0:
        if caps.allow_negative_amount:
            report.warnings.append(
                f"Preserved {report.negative_amount_rows} negative amount row(s) "
                "(permitted by allow_negative_amount=true for refunds/reversals/adjustments)."
            )
        else:
            report.errors.append(
                f"Column 'amount' has {report.negative_amount_rows} negative row(s) "
                "and allow_negative_amount=false."
            )
            report.is_valid = False
    if report.zero_amount_rows > 0:
        report.warnings.append(f"Column 'amount' has {report.zero_amount_rows} zero-value row(s).")

    # Pre/post balance negative checks when present
    for col in (
        "origin_balance_before",
        "destination_balance_before",
        "post_tx_origin_balance",
        "post_tx_destination_balance",
    ):
        if col in numeric_series:
            neg_count = int((numeric_series[col].notna() & (numeric_series[col] < 0)).sum())
            if neg_count > 0:
                report.negative_balance_rows[col] = neg_count
                report.warnings.append(
                    f"Column '{col}' has {neg_count} negative balance row(s)."
                )

    # Binary label checks only when present (unlabeled datasets are completely valid)
    for col in ("fraud_label", "rule_flag"):
        if col in numeric_series:
            series = numeric_series[col]
            bad_label_count = int((series.notna() & ~series.isin([0, 1])).sum())
            if bad_label_count > 0:
                report.invalid_label_values[col] = bad_label_count
                report.errors.append(
                    f"Column '{col}' has {bad_label_count} value(s) outside {{0, 1}}."
                )
                report.is_valid = False

    if not caps.has_fraud_label:
        report.warnings.append(
            "Dataset has no fraud_label column (unlabeled mode: profiling and "
            "unlabeled anomaly detection only)."
        )
    if not caps.can_run_graph_analysis:
        report.warnings.append(
            f"Graph analysis unavailable (origin_coverage={caps.origin_account_coverage:.2%}, "
            f"destination_coverage={caps.destination_account_coverage:.2%}, "
            f"min_required={caps.min_graph_id_coverage:.2%})."
        )

    return report


@dataclass
class ValidationReport:
    """Structured PaySim validation summary (preserved for Phase 2 compatibility)."""

    row_count: int
    column_count: int
    missing_columns: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    missing_values: dict[str, int] = field(default_factory=dict)
    non_numeric_values: dict[str, int] = field(default_factory=dict)
    exact_duplicate_rows: int = 0
    invalid_transaction_types: dict[str, int] = field(default_factory=dict)
    invalid_step_rows: int = 0
    negative_amount_rows: int = 0
    zero_amount_rows: int = 0
    negative_balance_rows: dict[str, int] = field(default_factory=dict)
    invalid_label_values: dict[str, int] = field(default_factory=dict)
    merchant_dest_rows: int = 0
    merchant_dest_nonzero_balance_rows: int = 0
    is_valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_dataset(df: pd.DataFrame) -> ValidationReport:
    """Run non-destructive validation checks on a raw PaySim DataFrame (Phase 2 API)."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    report = ValidationReport(row_count=int(len(df)), column_count=int(len(df.columns)))

    required_set = set(REQUIRED_RAW_COLUMNS)
    actual_cols = list(df.columns)
    report.missing_columns = [col for col in REQUIRED_RAW_COLUMNS if col not in actual_cols]
    report.unexpected_columns = [col for col in actual_cols if col not in required_set]

    if report.missing_columns:
        report.errors.append(f"Missing required columns: {report.missing_columns}")
        report.is_valid = False
        return report

    if report.row_count == 0:
        report.warnings.append("Dataset contains 0 rows.")
        return report

    for col in REQUIRED_RAW_COLUMNS:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            report.missing_values[col] = null_count
    if report.missing_values:
        report.warnings.append(f"Missing values detected: {report.missing_values}")

    numeric_series: dict[str, pd.Series] = {}
    for col in PAYSIM_NUMERIC_COLUMNS:
        coerced = pd.to_numeric(df[col], errors="coerce")
        invalid_parse_count = int((coerced.isna() & df[col].notna()).sum())
        if invalid_parse_count > 0:
            report.non_numeric_values[col] = invalid_parse_count
            report.errors.append(
                f"Column '{col}' has {invalid_parse_count} non-numeric value(s)."
            )
            report.is_valid = False
        numeric_series[col] = coerced

    report.exact_duplicate_rows = int(df.duplicated(subset=list(REQUIRED_RAW_COLUMNS)).sum())
    if report.exact_duplicate_rows > 0:
        report.warnings.append(
            f"Detected {report.exact_duplicate_rows} exact duplicate row(s)."
        )

    normalized_type = df["type"].astype("string").str.strip().str.upper()
    invalid_type_mask = normalized_type.notna() & ~normalized_type.isin(VALID_TRANSACTION_TYPES)
    if invalid_type_mask.any():
        counts = normalized_type[invalid_type_mask].value_counts().to_dict()
        report.invalid_transaction_types = {str(k): int(v) for k, v in counts.items()}
        report.errors.append(
            f"Invalid transaction types detected: {report.invalid_transaction_types}"
        )
        report.is_valid = False

    step = numeric_series["step"]
    invalid_step_mask = step.notna() & ((step < 0) | (step % 1 != 0))
    report.invalid_step_rows = int(invalid_step_mask.sum())
    if report.invalid_step_rows > 0:
        report.errors.append(
            f"Column 'step' has {report.invalid_step_rows} negative or non-integer row(s)."
        )
        report.is_valid = False

    amount = numeric_series["amount"]
    report.negative_amount_rows = int((amount.notna() & (amount < 0)).sum())
    report.zero_amount_rows = int((amount.notna() & (amount == 0)).sum())
    if report.negative_amount_rows > 0:
        report.errors.append(
            f"Column 'amount' has {report.negative_amount_rows} negative row(s)."
        )
        report.is_valid = False
    if report.zero_amount_rows > 0:
        report.warnings.append(
            f"Column 'amount' has {report.zero_amount_rows} zero-value row(s)."
        )

    for col in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        neg_count = int((numeric_series[col].notna() & (numeric_series[col] < 0)).sum())
        if neg_count > 0:
            report.negative_balance_rows[col] = neg_count
            report.warnings.append(
                f"Column '{col}' has {neg_count} negative balance row(s)."
            )

    for col in ("isFraud", "isFlaggedFraud"):
        series = numeric_series[col]
        bad_label_count = int((series.notna() & ~series.isin([0, 1])).sum())
        if bad_label_count > 0:
            report.invalid_label_values[col] = bad_label_count
            report.errors.append(
                f"Column '{col}' has {bad_label_count} value(s) outside {{0, 1}}."
            )
            report.is_valid = False

    name_dest = df["nameDest"].astype("string").str.strip()
    is_merchant = name_dest.notna() & name_dest.str.startswith("M")
    report.merchant_dest_rows = int(is_merchant.sum())
    old_dest = numeric_series["oldbalanceDest"]
    new_dest = numeric_series["newbalanceDest"]
    nonzero_merchant = is_merchant & (
        (old_dest.notna() & (old_dest != 0)) | (new_dest.notna() & (new_dest != 0))
    )
    report.merchant_dest_nonzero_balance_rows = int(nonzero_merchant.sum())

    if report.unexpected_columns:
        report.warnings.append(f"Unexpected extra columns present: {report.unexpected_columns}")

    return report
