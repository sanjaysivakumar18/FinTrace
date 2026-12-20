"""Non-assuming dataset schema inspector.

Profiles available columns, dtypes, null rates, cardinality, and value clues, then
emits candidate mappings strictly marked ``suggested_unconfirmed``. It NEVER applies
mappings automatically and explicitly reports conflicts for human review.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Final

import pandas as pd

from app.data_processing.canonical_schema import QUARANTINED_CANONICAL_COLUMNS

# Common ISO currency codes recognized ONLY as unconfirmed amount-column suffixes.
_KNOWN_CURRENCY_SUFFIXES: Final[frozenset[str]] = frozenset(
    {"inr", "usd", "eur", "gbp", "jpy", "aud", "cad", "sgd", "aed", "chf", "nzd", "hkd"}
)

# Exact/alias hints used ONLY to surface unconfirmed suggestions for human review.
_CANONICAL_NAME_HINTS: Final[dict[str, tuple[str, ...]]] = {
    "amount": (
        "amount",
        "amt",
        "tx_amount",
        "txn_amount",
        "transaction_amount",
        "trans_amount",
        "payment_amount",
        "value",
    ),
    "timestamp": (
        "timestamp",
        "event_time",
        "event_timestamp",
        "tx_time",
        "txn_time",
        "transaction_time",
        "trans_time",
        "datetime",
        "occurred_at",
        "created_at",
        "date",
    ),
    "time_step": ("step", "time", "elapsed", "hour", "time_step"),
    "transaction_id": (
        "transaction_id",
        "transaction_ref",
        "tx_id",
        "tx_ref",
        "txn_id",
        "txn_ref",
        "trans_id",
        "trans_ref",
        "reference_id",
        "id",
    ),
    "currency": ("currency", "currency_code", "ccy", "curr"),
    "transaction_type": (
        "type",
        "tx_type",
        "txn_type",
        "transaction_type",
        "payment_channel",
        "payment_type",
        "payment_method",
        "channel",
        "category",
        "method",
    ),
    "origin_account_id": (
        "nameorig",
        "origin_account",
        "origin_account_id",
        "orig_account",
        "source_account",
        "source_account_id",
        "src_account",
        "src_account_id",
        "from_account",
        "from_account_id",
        "sender",
        "sender_id",
        "sender_account",
        "payer_account",
        "account_from",
        "card_id",
    ),
    "destination_account_id": (
        "namedest",
        "dest_account",
        "dest_account_id",
        "destination_account",
        "destination_account_id",
        "to_account",
        "to_account_id",
        "dst_account",
        "dst_account_id",
        "receiver",
        "receiver_id",
        "receiver_account",
        "recipient",
        "recipient_id",
        "recipient_account",
        "payee_account",
        "merchant_id",
    ),
    "origin_balance_before": ("oldbalanceorg", "oldbalanceorig", "balance_before"),
    "destination_balance_before": ("oldbalancedest",),
    "post_tx_origin_balance": ("newbalanceorig", "newbalanceorg"),
    "post_tx_destination_balance": ("newbalancedest",),
    "fraud_label": (
        "isfraud",
        "is_fraud",
        "fraud_label",
        "fraud",
        "class",
        "label",
        "target",
    ),
    "rule_flag": ("isflaggedfraud", "flagged", "rule_flag", "alert_flag"),
}


@dataclass
class ColumnProfile:
    """Observed statistical/type profile for one raw dataset column."""

    name: str
    dtype: str
    null_count: int
    null_rate: float
    unique_count: int
    sample_values: list[Any] = field(default_factory=list)
    is_numeric: bool = False
    is_binary_01: bool = False
    has_negative_values: bool = False
    min_value: float | None = None
    max_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuggestedMapping:
    """Unconfirmed heuristic suggestion requiring explicit user confirmation."""

    canonical_field: str
    source_column: str
    reason: str
    status: str = "suggested_unconfirmed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SchemaInspectionReport:
    """Complete non-destructive inspection result for an arbitrary dataset."""

    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    potential_fraud_labels: list[str]
    suggested_mappings: list[SuggestedMapping]
    conflicts_requiring_confirmation: dict[str, list[str]]
    suggested_mapping_config: dict[str, Any] = field(default_factory=dict)
    missing_required_fields: list[str] = field(default_factory=list)
    unmapped_columns: list[str] = field(default_factory=list)
    requires_explicit_confirmation: bool = True
    warning: str = (
        "All suggested_mappings are unconfirmed candidates only. "
        "Review semantics carefully and provide an explicit confirmed mapping config "
        "or named adapter before running the pipeline."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_col_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum() or ch == "_")


def _strip_currency_suffix(norm_name: str) -> tuple[str, str | None]:
    """Strip a trailing '_<iso_currency>' suffix (e.g., transaction_amount_inr -> INR)."""
    parts = [p for p in norm_name.split("_") if p]
    if len(parts) >= 2 and parts[-1] in _KNOWN_CURRENCY_SUFFIXES:
        return "_".join(parts[:-1]), parts[-1].upper()
    return norm_name, None


def _looks_like_parseable_timestamp(series: pd.Series) -> bool:
    """Check whether a non-numeric column's sample values parse cleanly as timestamps."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return bool(series.notna().any())
    sample = series.dropna().head(20)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def _slugify_dataset_name(name: str | None) -> str:
    if not name:
        return ""
    stem = re.sub(r"\.(csv|tsv|parquet|json|jsonl)$", "", name.strip(), flags=re.IGNORECASE)
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_").lower()


def inspect_dataset_schema(
    df: pd.DataFrame,
    *,
    dataset_name: str | None = None,
) -> SchemaInspectionReport:
    """Inspect a raw DataFrame without modifying it or applying any mappings."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    row_count = int(len(df))
    profiles: list[ColumnProfile] = []
    potential_labels: list[str] = []
    candidates_by_canonical: dict[str, list[SuggestedMapping]] = {}
    detected_currencies: dict[str, str] = {}
    timestamp_parseable_cols: set[str] = set()
    numeric_cols: set[str] = set()
    binary_cols: set[str] = set()

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_rate = round((null_count / row_count) if row_count else 0.0, 6)
        unique_count = int(series.nunique(dropna=True))
        sample_vals = [
            v.item() if hasattr(v, "item") else v
            for v in series.dropna().head(3).tolist()
        ]

        is_num = False
        is_bin = False
        has_neg = False
        min_val: float | None = None
        max_val: float | None = None

        if pd.api.types.is_bool_dtype(series):
            is_bin = True
            non_null = series.dropna()
            if not non_null.empty:
                min_val = float(non_null.astype(int).min())
                max_val = float(non_null.astype(int).max())
        else:
            coerced = pd.to_numeric(series, errors="coerce")
            non_null_orig = int(series.notna().sum())
            non_null_num = int(coerced.notna().sum())
            if non_null_orig > 0 and non_null_num == non_null_orig:
                is_num = True
                min_val = float(coerced.min())
                max_val = float(coerced.max())
                has_neg = bool((coerced < 0).any())
                unique_nums = set(coerced.dropna().unique().tolist())
                if unique_nums and unique_nums.issubset({0, 1, 0.0, 1.0}):
                    is_bin = True
            elif non_null_orig > 0 and _looks_like_parseable_timestamp(series):
                timestamp_parseable_cols.add(str(col))

        if is_num:
            numeric_cols.add(str(col))
        if is_bin:
            binary_cols.add(str(col))

        profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=str(series.dtype),
                null_count=null_count,
                null_rate=null_rate,
                unique_count=unique_count,
                sample_values=sample_vals,
                is_numeric=is_num,
                is_binary_01=is_bin,
                has_negative_values=has_neg,
                min_value=min_val,
                max_value=max_val,
            )
        )

        norm = _normalize_col_name(str(col))
        norm_compact = norm.replace("_", "")
        norm_no_ccy, ccy_suffix = _strip_currency_suffix(norm)
        norm_no_ccy_compact = norm_no_ccy.replace("_", "")

        for canonical_field, hints in _CANONICAL_NAME_HINTS.items():
            matched_hint: str | None = None
            matched_ccy: str | None = None
            for hint in hints:
                hint_compact = hint.replace("_", "")
                if norm == hint or norm_compact == hint_compact:
                    matched_hint = hint
                    break
                if (
                    canonical_field == "amount"
                    and ccy_suffix is not None
                    and (norm_no_ccy == hint or norm_no_ccy_compact == hint_compact)
                ):
                    matched_hint = hint
                    matched_ccy = ccy_suffix
                    break

            if matched_hint is None:
                continue

            # Guard against obviously incompatible value types (never guess wrong types).
            if canonical_field == "amount" and not is_num:
                continue
            if canonical_field == "timestamp" and is_num:
                continue
            if canonical_field == "timestamp" and not is_num and str(col) not in timestamp_parseable_cols:
                continue

            reason = f"Column name similarity to '{matched_hint}'"
            if matched_ccy:
                reason += f" (currency suffix '{matched_ccy}')"
                detected_currencies[str(col)] = matched_ccy
            if canonical_field in {"fraud_label", "rule_flag"} and is_bin:
                reason += " and binary {0, 1} values detected"

            candidates_by_canonical.setdefault(canonical_field, []).append(
                SuggestedMapping(
                    canonical_field=canonical_field,
                    source_column=str(col),
                    reason=reason,
                )
            )

        if is_bin and (
            "fraud" in norm
            or "label" in norm
            or "target" in norm
            or "flag" in norm
            or norm == "class"
        ):
            potential_labels.append(str(col))

    suggestions: list[SuggestedMapping] = []
    conflicts: dict[str, list[str]] = {}
    for canonical_field in sorted(candidates_by_canonical.keys()):
        matches = candidates_by_canonical[canonical_field]
        suggestions.extend(matches)
        if len(matches) > 1:
            conflicts[canonical_field] = [m.source_column for m in matches]

    if len(potential_labels) > 1:
        conflicts.setdefault("fraud_label", potential_labels)

    # Build a dataset-specific UNCONFIRMED suggested mapping config from unique matches only.
    suggested_column_map: dict[str, str] = {}
    used_source_cols: set[str] = set()
    conflicted_source_cols: set[str] = {
        col for cols in conflicts.values() for col in cols
    }

    for canonical_field in sorted(candidates_by_canonical.keys()):
        if canonical_field in conflicts:
            continue
        matches = candidates_by_canonical[canonical_field]
        if len(matches) != 1:
            continue
        src_col = matches[0].source_column
        # For fraud_label/rule_flag require binary {0,1} values before pre-filling.
        if canonical_field in {"fraud_label", "rule_flag"} and src_col not in binary_cols:
            continue
        if src_col in used_source_cols:
            continue
        suggested_column_map[canonical_field] = src_col
        used_source_cols.add(src_col)

    # Preserve non-conflicting unmapped columns as explicit extra features.
    quarantined_set = set(QUARANTINED_CANONICAL_COLUMNS)
    explicit_extra_features: list[str] = []
    unmapped_columns: list[str] = []
    for profile in profiles:
        col_name = profile.name
        if col_name in used_source_cols:
            continue
        unmapped_columns.append(col_name)
        if col_name in conflicted_source_cols:
            continue
        if col_name in quarantined_set:
            continue
        explicit_extra_features.append(col_name)

    missing_required: list[str] = []
    if "amount" not in suggested_column_map:
        missing_required.append("amount")

    time_unit = "none"
    if "timestamp" in suggested_column_map:
        time_unit = "timestamp"
    elif "time_step" in suggested_column_map:
        time_unit = "hour"

    default_currency = None
    amount_col = suggested_column_map.get("amount")
    if amount_col and amount_col in detected_currencies and "currency" not in suggested_column_map:
        default_currency = detected_currencies[amount_col]

    suggested_mapping_config: dict[str, Any] = {
        "dataset_name": _slugify_dataset_name(dataset_name),
        "confirmed": False,
        "time_unit": time_unit,
        "amount_unit": "major_unit" if amount_col else "unspecified",
        "default_currency": default_currency,
        "allow_negative_amount": False,
        "min_graph_id_coverage": 0.5,
        "allowed_transaction_types": None,
        "column_map": suggested_column_map,
        "explicit_extra_features": explicit_extra_features,
        "explicit_leakage_exclusions": [],
    }

    return SchemaInspectionReport(
        row_count=row_count,
        column_count=int(len(df.columns)),
        columns=profiles,
        potential_fraud_labels=sorted(set(potential_labels)),
        suggested_mappings=suggestions,
        conflicts_requiring_confirmation=conflicts,
        suggested_mapping_config=suggested_mapping_config,
        missing_required_fields=missing_required,
        unmapped_columns=unmapped_columns,
    )

