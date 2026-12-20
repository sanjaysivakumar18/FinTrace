"""Canonical transaction schema and dataset capability definitions.

FraudMind's core data validation, cleaning, and feature-engineering layers operate on
these dataset-independent canonical column names rather than any single source schema
(such as PaySim). Dataset-specific rules live exclusively inside ``adapters/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Final, Literal

import pandas as pd

TimeUnit = Literal["second", "minute", "hour", "day", "timestamp", "none"]
AnalysisMode = Literal[
    "supervised_fraud_detection",
    "unlabeled_anomaly_detection",
    "profiling_only",
]

CANONICAL_REQUIRED_COLUMNS: Final[tuple[str, ...]] = ("amount",)

CANONICAL_OPTIONAL_COLUMNS: Final[tuple[str, ...]] = (
    "transaction_id",
    "timestamp",
    "time_step",
    "currency",
    "transaction_type",
    "origin_account_id",
    "destination_account_id",
    "origin_account_type",
    "destination_account_type",
    "origin_balance_before",
    "destination_balance_before",
    "post_tx_origin_balance",
    "post_tx_destination_balance",
    "rule_flag",
    "fraud_label",
)

ALL_CANONICAL_COLUMNS: Final[tuple[str, ...]] = (
    CANONICAL_REQUIRED_COLUMNS + CANONICAL_OPTIONAL_COLUMNS
)

CANONICAL_NUMERIC_COLUMNS: Final[tuple[str, ...]] = (
    "time_step",
    "amount",
    "origin_balance_before",
    "destination_balance_before",
    "post_tx_origin_balance",
    "post_tx_destination_balance",
    "rule_flag",
    "fraud_label",
)

CANONICAL_STRING_COLUMNS: Final[tuple[str, ...]] = (
    "transaction_id",
    "currency",
    "transaction_type",
    "origin_account_id",
    "destination_account_id",
    "origin_account_type",
    "destination_account_type",
)

# Columns that must NEVER enter predictive features by default because they either
# encode the target, represent rule-based alerts, or reflect post-transaction state.
QUARANTINED_CANONICAL_COLUMNS: Final[tuple[str, ...]] = (
    "fraud_label",
    "rule_flag",
    "post_tx_origin_balance",
    "post_tx_destination_balance",
)

CANONICAL_IDENTIFIER_COLUMNS: Final[tuple[str, ...]] = (
    "transaction_id",
    "origin_account_id",
    "destination_account_id",
)

CANONICAL_AUDIT_COLUMNS: Final[tuple[str, ...]] = ("source_row_id",)

DEFAULT_MIN_GRAPH_ID_COVERAGE: Final[float] = 0.50
EXTRA_FEATURE_PREFIX: Final[str] = "ext_"


@dataclass
class DatasetCapabilities:
    """Explicit report of what analyses a mapped dataset can safely support."""

    dataset_name: str
    adapter_name: str
    row_count: int
    time_unit: TimeUnit = "none"
    amount_unit: str = "unspecified"
    default_currency: str | None = None
    has_currency_column: bool = False
    has_timestamp: bool = False
    has_time_step: bool = False
    has_transaction_type: bool = False
    has_origin_account: bool = False
    has_destination_account: bool = False
    origin_account_coverage: float = 0.0
    destination_account_coverage: float = 0.0
    min_graph_id_coverage: float = DEFAULT_MIN_GRAPH_ID_COVERAGE
    has_pre_tx_origin_balance: bool = False
    has_pre_tx_destination_balance: bool = False
    has_fraud_label: bool = False
    fraud_label_distinct_values: list[int] = field(default_factory=list)
    allow_negative_amount: bool = False
    can_build_origin_history: bool = False
    can_build_destination_history: bool = False
    can_run_graph_analysis: bool = False
    can_run_profiling: bool = True
    can_run_supervised_fraud_detection: bool = False
    can_run_unlabeled_anomaly_detection: bool = False
    recommended_mode: AnalysisMode = "profiling_only"
    quarantined_leakage_columns: list[str] = field(default_factory=list)
    extra_feature_columns: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CanonicalDataset:
    """Container pairing a canonical transaction DataFrame with metadata & rules."""

    df: pd.DataFrame
    capabilities: DatasetCapabilities
    allowed_transaction_types: frozenset[str] | None = None
    source_column_map: dict[str, str] = field(default_factory=dict)
    source_path: str | None = None


def compute_capabilities(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    adapter_name: str,
    time_unit: TimeUnit = "none",
    amount_unit: str = "unspecified",
    default_currency: str | None = None,
    allow_negative_amount: bool = False,
    min_graph_id_coverage: float = DEFAULT_MIN_GRAPH_ID_COVERAGE,
    extra_feature_columns: list[str] | None = None,
    additional_quarantined_columns: list[str] | None = None,
) -> DatasetCapabilities:
    """Derive explicit, non-assumed capabilities from a canonical DataFrame."""
    row_count = int(len(df))
    cols = set(df.columns)

    has_timestamp = "timestamp" in cols and bool(df["timestamp"].notna().any())
    has_time_step = "time_step" in cols and bool(df["time_step"].notna().any())
    has_currency_column = "currency" in cols and bool(df["currency"].notna().any())
    has_transaction_type = "transaction_type" in cols and bool(
        df["transaction_type"].notna().any()
    )

    origin_coverage = 0.0
    if "origin_account_id" in cols and row_count > 0:
        series = df["origin_account_id"].astype("string").str.strip()
        origin_coverage = round(float((series.notna() & (series != "")).mean()), 6)

    dest_coverage = 0.0
    if "destination_account_id" in cols and row_count > 0:
        series = df["destination_account_id"].astype("string").str.strip()
        dest_coverage = round(float((series.notna() & (series != "")).mean()), 6)

    has_origin = origin_coverage > 0.0
    has_dest = dest_coverage > 0.0
    can_graph = (
        has_origin
        and has_dest
        and origin_coverage >= min_graph_id_coverage
        and dest_coverage >= min_graph_id_coverage
    )

    has_pre_orig = "origin_balance_before" in cols and bool(
        df["origin_balance_before"].notna().any()
    )
    has_pre_dest = "destination_balance_before" in cols and bool(
        df["destination_balance_before"].notna().any()
    )

    has_label = False
    label_values: list[int] = []
    if "fraud_label" in cols:
        coerced_label = pd.to_numeric(df["fraud_label"], errors="coerce").dropna()
        if not coerced_label.empty:
            has_label = True
            unique_vals = sorted(
                {int(v) for v in coerced_label.unique() if float(v).is_integer()}
            )
            label_values = unique_vals

    extra_cols = sorted(
        col for col in (extra_feature_columns or []) if col in cols
    )
    quarantined = sorted(
        (set(QUARANTINED_CANONICAL_COLUMNS) & cols)
        | (set(additional_quarantined_columns or []) & cols)
    )

    can_profile = row_count > 0
    # Supervised fraud detection requires a binary fraud label column containing both classes.
    can_supervised = has_label and set(label_values) == {0, 1}
    # Unlabeled anomaly detection requires rows and at least one non-quarantined signal.
    has_signal = (
        ("amount" in cols and bool(df["amount"].notna().any()))
        or has_pre_orig
        or has_pre_dest
        or bool(extra_cols)
    )
    can_unlabeled = row_count > 0 and has_signal

    if can_supervised:
        recommended: AnalysisMode = "supervised_fraud_detection"
    elif can_unlabeled:
        recommended = "unlabeled_anomaly_detection"
    else:
        recommended = "profiling_only"

    notes: list[str] = []
    if amount_unit == "unspecified" and default_currency is None and not has_currency_column:
        notes.append(
            "Currency and amount unit are unspecified; do not compare amounts across "
            "datasets without confirming scale and currency."
        )
    if not has_label:
        notes.append(
            "Dataset has no fraud_label; supervised training is disabled. "
            "Only profiling and unlabeled anomaly detection are applicable."
        )
    elif not can_supervised:
        notes.append(
            f"fraud_label has distinct values {label_values}; supervised binary "
            "fraud detection requires both 0 and 1."
        )
    if not can_graph:
        notes.append(
            f"Graph analysis disabled (origin_coverage={origin_coverage:.2%}, "
            f"destination_coverage={dest_coverage:.2%}, "
            f"required_min={min_graph_id_coverage:.2%})."
        )
    if not has_timestamp and not has_time_step:
        notes.append(
            "No timestamp or time_step mapped; temporal ordering, time-gap features, "
            "and chronological splitting are unavailable."
        )

    return DatasetCapabilities(
        dataset_name=dataset_name,
        adapter_name=adapter_name,
        row_count=row_count,
        time_unit=time_unit,
        amount_unit=amount_unit,
        default_currency=default_currency,
        has_currency_column=has_currency_column,
        has_timestamp=has_timestamp,
        has_time_step=has_time_step,
        has_transaction_type=has_transaction_type,
        has_origin_account=has_origin,
        has_destination_account=has_dest,
        origin_account_coverage=origin_coverage,
        destination_account_coverage=dest_coverage,
        min_graph_id_coverage=min_graph_id_coverage,
        has_pre_tx_origin_balance=has_pre_orig,
        has_pre_tx_destination_balance=has_pre_dest,
        has_fraud_label=has_label,
        fraud_label_distinct_values=label_values,
        allow_negative_amount=allow_negative_amount,
        can_build_origin_history=has_origin,
        can_build_destination_history=has_dest,
        can_run_graph_analysis=can_graph,
        can_run_profiling=can_profile,
        can_run_supervised_fraud_detection=can_supervised,
        can_run_unlabeled_anomaly_detection=can_unlabeled,
        recommended_mode=recommended,
        quarantined_leakage_columns=quarantined,
        extra_feature_columns=extra_cols,
        notes=notes,
    )

