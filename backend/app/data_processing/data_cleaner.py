"""Non-destructive canonical and PaySim-compatible data cleaning.

Outliers, unusual amounts, and (when configured) legitimate negative refunds/reversals
are intentionally preserved because they may carry critical financial signal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.data_processing.canonical_schema import (
    CANONICAL_NUMERIC_COLUMNS,
    CANONICAL_STRING_COLUMNS,
    CanonicalDataset,
    compute_capabilities,
)
from app.data_processing.data_validation import VALID_TRANSACTION_TYPES
from app.data_processing.dataset_loader import PAYSIM_NUMERIC_COLUMNS, REQUIRED_RAW_COLUMNS


@dataclass
class CleaningSummary:
    """Audit summary describing every transformation performed during cleaning."""

    input_rows: int
    output_rows: int
    dropped_exact_duplicates: int
    dropped_invalid_rows: int
    missing_values_filled: dict[str, int]
    missing_indicator_columns: list[str]
    preserved_zero_amount_rows: int
    preserved_negative_amount_rows: int = 0
    preserved_outliers_note: str = (
        "High-value and unusual transactions are intentionally preserved."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_canonical(
    canonical_ds: CanonicalDataset,
    *,
    drop_duplicates: bool = True,
) -> tuple[CanonicalDataset, CleaningSummary]:
    """Clean any CanonicalDataset without dropping valid rows with missing optional IDs."""
    caps = canonical_ds.capabilities
    cleaned = canonical_ds.df.copy()
    input_rows = int(len(cleaned))

    if "source_row_id" not in cleaned.columns:
        cleaned["source_row_id"] = np.arange(input_rows, dtype=np.int64)

    # Standardize present string columns (do not fail or drop rows if optional IDs are null).
    for col in CANONICAL_STRING_COLUMNS:
        if col in cleaned.columns:
            series = cleaned[col].astype("string").str.strip()
            if col in {"transaction_type", "currency"}:
                series = series.str.upper()
            series = series.mask(series == "", pd.NA)
            cleaned[col] = series

    # Coerce present canonical numeric columns explicitly.
    for col in CANONICAL_NUMERIC_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "timestamp" in cleaned.columns:
        cleaned["timestamp"] = pd.to_datetime(
            cleaned["timestamp"], errors="coerce", utc=True
        )

    # Exact duplicate removal across non-audit columns.
    check_cols = [col for col in cleaned.columns if col != "source_row_id"]
    dropped_exact_duplicates = 0
    if drop_duplicates and check_cols:
        dup_mask = cleaned.duplicated(subset=check_cols, keep="first")
        dropped_exact_duplicates = int(dup_mask.sum())
        cleaned = cleaned.loc[~dup_mask].copy()

    # Structural validity mask (only strictly impossible values are dropped).
    valid_mask = pd.Series(True, index=cleaned.index)
    if "amount" not in cleaned.columns:
        raise ValueError("Canonical dataset is missing required column 'amount'.")
    valid_mask &= cleaned["amount"].notna()
    if not caps.allow_negative_amount:
        valid_mask &= cleaned["amount"] >= 0

    if "transaction_type" in cleaned.columns and canonical_ds.allowed_transaction_types:
        tx_type = cleaned["transaction_type"]
        valid_mask &= tx_type.isna() | tx_type.isin(canonical_ds.allowed_transaction_types)

    for label_col in ("fraud_label", "rule_flag"):
        if label_col in cleaned.columns:
            valid_mask &= cleaned[label_col].isna() | cleaned[label_col].isin([0, 1])

    dropped_invalid_rows = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].copy()

    # Preserve missing optional balance values using explicit *_was_missing indicators.
    missing_values_filled: dict[str, int] = {}
    missing_indicator_columns: list[str] = []
    for col in (
        "origin_balance_before",
        "destination_balance_before",
        "post_tx_origin_balance",
        "post_tx_destination_balance",
    ):
        if col in cleaned.columns:
            miss_mask = cleaned[col].isna()
            miss_count = int(miss_mask.sum())
            if miss_count > 0:
                flag_col = f"{col}_was_missing"
                cleaned[flag_col] = miss_mask.astype(np.int8)
                cleaned[col] = cleaned[col].fillna(0.0)
                missing_values_filled[col] = miss_count
                missing_indicator_columns.append(flag_col)

    # Flag missing optional account IDs without discarding valid transactions.
    for id_col in ("origin_account_id", "destination_account_id"):
        if id_col in cleaned.columns:
            miss_mask = cleaned[id_col].isna()
            if miss_mask.any():
                cleaned[f"{id_col}_missing"] = miss_mask.astype(np.int8)

    # Cast clean compact dtypes.
    cleaned["amount"] = cleaned["amount"].astype(np.float64)
    cleaned["is_zero_amount"] = (cleaned["amount"] == 0).astype(np.int8)
    cleaned["is_negative_amount"] = (cleaned["amount"] < 0).astype(np.int8)
    preserved_zero_amount_rows = int(cleaned["is_zero_amount"].sum())
    preserved_negative_amount_rows = int(cleaned["is_negative_amount"].sum())

    if "time_step" in cleaned.columns:
        cleaned["time_step"] = cleaned["time_step"].astype(np.float64)
    if "transaction_type" in cleaned.columns:
        cleaned["transaction_type"] = cleaned["transaction_type"].astype("category")
    for col in (
        "origin_balance_before",
        "destination_balance_before",
        "post_tx_origin_balance",
        "post_tx_destination_balance",
    ):
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(np.float64)
    for label_col in ("fraud_label", "rule_flag"):
        if label_col in cleaned.columns and not cleaned[label_col].isna().any():
            cleaned[label_col] = cleaned[label_col].astype(np.int8)

    # Deterministic causal sort based on available time field.
    sort_cols: list[str] = []
    if "timestamp" in cleaned.columns and cleaned["timestamp"].notna().any():
        sort_cols.append("timestamp")
    elif "time_step" in cleaned.columns and cleaned["time_step"].notna().any():
        sort_cols.append("time_step")
    sort_cols.append("source_row_id")
    cleaned = cleaned.sort_values(sort_cols, kind="mergesort", na_position="last").reset_index(
        drop=True
    )

    additional_quarantined = [
        col for col in caps.quarantined_leakage_columns if col.startswith("quarantined_")
    ]
    updated_caps = compute_capabilities(
        cleaned,
        dataset_name=caps.dataset_name,
        adapter_name=caps.adapter_name,
        time_unit=caps.time_unit,
        amount_unit=caps.amount_unit,
        default_currency=caps.default_currency,
        allow_negative_amount=caps.allow_negative_amount,
        min_graph_id_coverage=caps.min_graph_id_coverage,
        extra_feature_columns=caps.extra_feature_columns,
        additional_quarantined_columns=additional_quarantined,
    )
    cleaned_ds = CanonicalDataset(
        df=cleaned,
        capabilities=updated_caps,
        allowed_transaction_types=canonical_ds.allowed_transaction_types,
        source_column_map=dict(canonical_ds.source_column_map),
        source_path=canonical_ds.source_path,
    )
    summary = CleaningSummary(
        input_rows=input_rows,
        output_rows=int(len(cleaned)),
        dropped_exact_duplicates=dropped_exact_duplicates,
        dropped_invalid_rows=dropped_invalid_rows,
        missing_values_filled=missing_values_filled,
        missing_indicator_columns=missing_indicator_columns,
        preserved_zero_amount_rows=preserved_zero_amount_rows,
        preserved_negative_amount_rows=preserved_negative_amount_rows,
    )
    return cleaned_ds, summary


def clean_dataset(
    df: pd.DataFrame,
    *,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, CleaningSummary]:
    """Return a cleaned copy of a raw PaySim DataFrame (Phase 2 backwards compatibility)."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    missing_columns = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Cannot clean dataset; missing required columns: {missing_columns}")

    input_rows = int(len(df))
    cleaned = df.loc[:, list(REQUIRED_RAW_COLUMNS)].copy()
    cleaned["source_row_id"] = np.arange(input_rows, dtype=np.int64)

    cleaned["type"] = cleaned["type"].astype("string").str.strip().str.upper()
    cleaned["nameOrig"] = cleaned["nameOrig"].astype("string").str.strip()
    cleaned["nameDest"] = cleaned["nameDest"].astype("string").str.strip()

    for col in PAYSIM_NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    dropped_exact_duplicates = 0
    if drop_duplicates:
        dup_mask = cleaned.duplicated(subset=list(REQUIRED_RAW_COLUMNS), keep="first")
        dropped_exact_duplicates = int(dup_mask.sum())
        cleaned = cleaned.loc[~dup_mask].copy()

    valid_type = cleaned["type"].notna() & cleaned["type"].isin(VALID_TRANSACTION_TYPES)
    valid_ids = (
        cleaned["nameOrig"].notna()
        & (cleaned["nameOrig"] != "")
        & cleaned["nameDest"].notna()
        & (cleaned["nameDest"] != "")
    )
    valid_step = (
        cleaned["step"].notna()
        & (cleaned["step"] >= 0)
        & (cleaned["step"] % 1 == 0)
    )
    valid_amount = cleaned["amount"].notna() & (cleaned["amount"] >= 0)
    valid_labels = (
        cleaned["isFraud"].isin([0, 1]) & cleaned["isFlaggedFraud"].isin([0, 1])
    )

    valid_mask = valid_type & valid_ids & valid_step & valid_amount & valid_labels
    dropped_invalid_rows = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].copy()

    missing_values_filled: dict[str, int] = {}
    missing_indicator_columns: list[str] = []
    for col in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        miss_mask = cleaned[col].isna()
        miss_count = int(miss_mask.sum())
        if miss_count > 0:
            flag_col = f"{col}_was_missing"
            cleaned[flag_col] = miss_mask.astype(np.int8)
            cleaned[col] = cleaned[col].fillna(0.0)
            missing_values_filled[col] = miss_count
            missing_indicator_columns.append(flag_col)

    cleaned["step"] = cleaned["step"].astype(np.int32)
    cleaned["type"] = cleaned["type"].astype("category")
    cleaned["amount"] = cleaned["amount"].astype(np.float64)
    cleaned["oldbalanceOrg"] = cleaned["oldbalanceOrg"].astype(np.float64)
    cleaned["newbalanceOrig"] = cleaned["newbalanceOrig"].astype(np.float64)
    cleaned["oldbalanceDest"] = cleaned["oldbalanceDest"].astype(np.float64)
    cleaned["newbalanceDest"] = cleaned["newbalanceDest"].astype(np.float64)
    cleaned["isFraud"] = cleaned["isFraud"].astype(np.int8)
    cleaned["isFlaggedFraud"] = cleaned["isFlaggedFraud"].astype(np.int8)

    cleaned["is_orig_merchant"] = (
        cleaned["nameOrig"].str.startswith("M").fillna(False).astype(np.int8)
    )
    cleaned["is_dest_merchant"] = (
        cleaned["nameDest"].str.startswith("M").fillna(False).astype(np.int8)
    )
    cleaned["is_zero_amount"] = (cleaned["amount"] == 0).astype(np.int8)

    preserved_zero_amount_rows = int(cleaned["is_zero_amount"].sum())
    cleaned = cleaned.sort_values(["step", "source_row_id"], kind="mergesort").reset_index(
        drop=True
    )

    summary = CleaningSummary(
        input_rows=input_rows,
        output_rows=int(len(cleaned)),
        dropped_exact_duplicates=dropped_exact_duplicates,
        dropped_invalid_rows=dropped_invalid_rows,
        missing_values_filled=missing_values_filled,
        missing_indicator_columns=missing_indicator_columns,
        preserved_zero_amount_rows=preserved_zero_amount_rows,
    )
    return cleaned, summary
