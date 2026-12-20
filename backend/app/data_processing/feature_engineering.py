"""Leakage-free canonical and PaySim-compatible feature engineering.

Dataset-independent policy:
- Quarantined columns (``fraud_label``, ``rule_flag``, ``post_tx_origin_balance``,
  ``post_tx_destination_balance``, and any ``quarantined_*`` columns) are strictly
  excluded from predictive features.
- Account identifiers (``transaction_id``, ``origin_account_id``, ``destination_account_id``),
  raw categorical text columns (``transaction_type``, ``currency``, ``*_account_type``),
  raw ``timestamp``, and ``source_row_id`` never enter ``X`` directly.
- Features are generated ONLY when the underlying canonical fields are present in
  ``DatasetCapabilities`` (no hardcoded PaySim columns in the canonical path).
- Existing PaySim functions (``engineer_features``, ``build_feature_matrix``) remain
  intact for Phase 2 backwards compatibility.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from app.data_processing.canonical_schema import (
    CANONICAL_AUDIT_COLUMNS,
    CANONICAL_IDENTIFIER_COLUMNS,
    QUARANTINED_CANONICAL_COLUMNS,
    CanonicalDataset,
    compute_capabilities,
)

# Phase 2 PaySim-compatible constants (preserved for backwards compatibility).
TARGET_COLUMN: Final[str] = "isFraud"

EXCLUDED_LEAKAGE_COLUMNS: Final[tuple[str, ...]] = (
    "isFraud",
    "isFlaggedFraud",
    "newbalanceOrig",
    "newbalanceDest",
)

IDENTIFIER_COLUMNS: Final[tuple[str, ...]] = (
    "nameOrig",
    "nameDest",
)

AUDIT_COLUMNS: Final[tuple[str, ...]] = ("source_row_id",)

TYPE_CATEGORIES: Final[tuple[str, ...]] = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)


def _add_strictly_past_entity_features(
    df: pd.DataFrame,
    entity_col: str,
    prefix: str,
    time_col: str | None = None,
    time_unit: str = "none",
) -> pd.DataFrame:
    """Compute strictly past transaction history features per account identifier.

    Rows with missing entity IDs receive safe zero/sentinel values instead of leaking
    across rows grouped under NaN.
    """
    valid_mask = df[entity_col].notna()
    prior_tx_count = np.zeros(len(df), dtype=np.int32)
    prior_total_amount = np.zeros(len(df), dtype=np.float64)
    has_prior_tx = np.zeros(len(df), dtype=np.int8)
    time_since_prev = np.full(len(df), -1.0, dtype=np.float32)
    same_time_as_prev = np.zeros(len(df), dtype=np.int8)

    if valid_mask.any():
        sub = df.loc[valid_mask]
        grouped = sub.groupby(entity_col, sort=False, observed=True)

        counts = grouped.cumcount().to_numpy(dtype=np.int32)
        prior_amt = (grouped["amount"].cumsum() - sub["amount"]).to_numpy(dtype=np.float64)
        prior_tx_count[valid_mask.to_numpy()] = counts
        prior_total_amount[valid_mask.to_numpy()] = prior_amt
        has_prior_tx[valid_mask.to_numpy()] = (counts > 0).astype(np.int8)

        if time_col is not None and time_col in sub.columns:
            prev_t = grouped[time_col].shift(1)
            if time_unit == "timestamp":
                delta = (sub[time_col] - prev_t).dt.total_seconds().astype(np.float32)
            else:
                delta = (sub[time_col] - prev_t).astype(np.float32)
            same_flag = (delta == 0).fillna(False).astype(np.int8).to_numpy()
            time_since_prev[valid_mask.to_numpy()] = delta.fillna(-1.0).to_numpy(
                dtype=np.float32
            )
            same_time_as_prev[valid_mask.to_numpy()] = same_flag

    df[f"{prefix}_prior_tx_count"] = prior_tx_count
    df[f"{prefix}_prior_total_amount"] = prior_total_amount
    df[f"{prefix}_has_prior_tx"] = has_prior_tx
    if time_col is not None:
        df[f"{prefix}_time_since_prev_tx"] = time_since_prev
        df[f"{prefix}_same_time_as_prev"] = same_time_as_prev
    return df


def engineer_canonical_features(canonical_ds: CanonicalDataset) -> CanonicalDataset:
    """Generate leakage-free canonical features based on available DatasetCapabilities."""
    caps = canonical_ds.capabilities
    df = canonical_ds.df.copy()

    if "source_row_id" not in df.columns:
        df["source_row_id"] = np.arange(len(df), dtype=np.int64)

    # Determine deterministic causal ordering from available time column.
    time_col: str | None = None
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        time_col = "timestamp"
        df = df.sort_values(
            ["timestamp", "source_row_id"], kind="mergesort", na_position="last"
        ).reset_index(drop=True)
    elif "time_step" in df.columns and df["time_step"].notna().any():
        time_col = "time_step"
        df = df.sort_values(
            ["time_step", "source_row_id"], kind="mergesort", na_position="last"
        ).reset_index(drop=True)
    else:
        df = df.sort_values(["source_row_id"], kind="mergesort").reset_index(drop=True)

    # --- Time features (only when time information is present) ---
    if time_col == "timestamp":
        hour = df["timestamp"].dt.hour.fillna(-1).astype(np.int8)
        dow = df["timestamp"].dt.dayofweek.fillna(-1).astype(np.int8)
        df["hour_of_day"] = hour
        df["day_of_week"] = dow
        valid_h = hour >= 0
        angle = np.where(valid_h, (2.0 * np.pi * hour.astype(np.float64)) / 24.0, 0.0)
        df["hour_sin"] = np.where(valid_h, np.sin(angle), 0.0).astype(np.float32)
        df["hour_cos"] = np.where(valid_h, np.cos(angle), 0.0).astype(np.float32)
    elif time_col == "time_step":
        step = df["time_step"].astype(np.float64)
        if caps.time_unit == "hour":
            hour = (step % 24).fillna(-1).astype(np.int8)
            df["hour_of_day"] = hour
            df["day_index"] = (step // 24).fillna(-1).astype(np.int16)
            valid_h = hour >= 0
            angle = np.where(valid_h, (2.0 * np.pi * hour.astype(np.float64)) / 24.0, 0.0)
            df["hour_sin"] = np.where(valid_h, np.sin(angle), 0.0).astype(np.float32)
            df["hour_cos"] = np.where(valid_h, np.cos(angle), 0.0).astype(np.float32)
        elif caps.time_unit == "second":
            hour = ((step // 3600) % 24).fillna(-1).astype(np.int8)
            df["hour_of_day"] = hour
            df["day_index"] = (step // 86400).fillna(-1).astype(np.int16)
            valid_h = hour >= 0
            angle = np.where(valid_h, (2.0 * np.pi * hour.astype(np.float64)) / 24.0, 0.0)
            df["hour_sin"] = np.where(valid_h, np.sin(angle), 0.0).astype(np.float32)
            df["hour_cos"] = np.where(valid_h, np.cos(angle), 0.0).astype(np.float32)
        elif caps.time_unit == "minute":
            hour = ((step // 60) % 24).fillna(-1).astype(np.int8)
            df["hour_of_day"] = hour
            df["day_index"] = (step // 1440).fillna(-1).astype(np.int16)
            valid_h = hour >= 0
            angle = np.where(valid_h, (2.0 * np.pi * hour.astype(np.float64)) / 24.0, 0.0)
            df["hour_sin"] = np.where(valid_h, np.sin(angle), 0.0).astype(np.float32)
            df["hour_cos"] = np.where(valid_h, np.cos(angle), 0.0).astype(np.float32)

    # --- Amount features (safe for refunds/reversals when negative amounts exist) ---
    amount = df["amount"].astype(np.float64)
    df["abs_amount"] = np.abs(amount).astype(np.float64)
    df["signed_log1p_amount"] = (np.sign(amount) * np.log1p(np.abs(amount))).astype(
        np.float64
    )
    if "is_zero_amount" not in df.columns:
        df["is_zero_amount"] = (amount == 0).astype(np.int8)
    if "is_negative_amount" not in df.columns:
        df["is_negative_amount"] = (amount < 0).astype(np.int8)

    # --- Pre-transaction balance features (only when mapped; NEVER post-tx balances) ---
    if "origin_balance_before" in df.columns:
        old_orig = df["origin_balance_before"].astype(np.float64)
        df["orig_balance_zero_before"] = (old_orig == 0).astype(np.int8)
        df["exceeds_orig_balance_before"] = (amount > old_orig).astype(np.int8)
        df["amount_to_orig_balance_ratio"] = np.where(
            old_orig > 0, amount / old_orig, -1.0
        ).astype(np.float64)

    if "destination_balance_before" in df.columns:
        old_dest = df["destination_balance_before"].astype(np.float64)
        df["dest_balance_zero_before"] = (old_dest == 0).astype(np.int8)
        df["amount_to_dest_balance_ratio"] = np.where(
            old_dest > 0, amount / old_dest, -1.0
        ).astype(np.float64)

    # --- Optional transaction_type one-hot (adapter categories or observed categories) ---
    if "transaction_type" in df.columns:
        type_str = df["transaction_type"].astype("string").str.strip().str.upper()
        if canonical_ds.allowed_transaction_types:
            categories = sorted(canonical_ds.allowed_transaction_types)
        else:
            categories = sorted(str(v) for v in type_str.dropna().unique().tolist())
        for cat in categories:
            safe_cat = "".join(ch if ch.isalnum() else "_" for ch in cat)
            df[f"tx_type_{safe_cat}"] = (type_str == cat).fillna(False).astype(np.int8)

    # --- Optional account type indicator (adapter-supplied, never hardcoded M*/C*) ---
    for acct_prefix, col_name in (
        ("orig", "origin_account_type"),
        ("dest", "destination_account_type"),
    ):
        if col_name in df.columns:
            acct_type = df[col_name].astype("string").str.strip().str.lower()
            df[f"is_{acct_prefix}_merchant"] = (
                (acct_type == "merchant").fillna(False).astype(np.int8)
            )

    # --- Strictly causal per-account history (only when account IDs exist) ---
    if "origin_account_id" in df.columns and caps.has_origin_account:
        df = _add_strictly_past_entity_features(
            df,
            entity_col="origin_account_id",
            prefix="orig",
            time_col=time_col,
            time_unit="timestamp" if time_col == "timestamp" else caps.time_unit,
        )
    if "destination_account_id" in df.columns and caps.has_destination_account:
        df = _add_strictly_past_entity_features(
            df,
            entity_col="destination_account_id",
            prefix="dest",
            time_col=time_col,
            time_unit="timestamp" if time_col == "timestamp" else caps.time_unit,
        )

    additional_quarantined = [
        col for col in caps.quarantined_leakage_columns if col.startswith("quarantined_")
    ]
    updated_caps = compute_capabilities(
        df,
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
    return CanonicalDataset(
        df=df,
        capabilities=updated_caps,
        allowed_transaction_types=canonical_ds.allowed_transaction_types,
        source_column_map=dict(canonical_ds.source_column_map),
        source_path=canonical_ds.source_path,
    )


def get_canonical_predictive_columns(canonical_ds: CanonicalDataset) -> list[str]:
    """Return allowed numeric predictive columns, excluding quarantined & metadata fields."""
    df = canonical_ds.df
    caps = canonical_ds.capabilities
    blocked = (
        set(QUARANTINED_CANONICAL_COLUMNS)
        | set(CANONICAL_IDENTIFIER_COLUMNS)
        | set(CANONICAL_AUDIT_COLUMNS)
        | set(caps.quarantined_leakage_columns)
        | {
            "timestamp",
            "transaction_type",
            "currency",
            "origin_account_type",
            "destination_account_type",
        }
    )
    result: list[str] = []
    for col in df.columns:
        if col in blocked or col.startswith("quarantined_"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            result.append(col)
    return result


def build_canonical_feature_matrix(
    canonical_ds: CanonicalDataset,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Extract leakage-free ``X`` and optional target ``y`` (``None`` when unlabeled)."""
    df = canonical_ds.df
    feature_cols = get_canonical_predictive_columns(canonical_ds)
    forbidden = (
        set(QUARANTINED_CANONICAL_COLUMNS)
        | set(CANONICAL_IDENTIFIER_COLUMNS)
        | set(CANONICAL_AUDIT_COLUMNS)
        | set(canonical_ds.capabilities.quarantined_leakage_columns)
    )
    leaked = sorted(forbidden & set(feature_cols))
    if leaked:
        raise ValueError(f"Leakage guard triggered; forbidden columns in X: {leaked}")

    X = df.loc[:, feature_cols].copy()
    if canonical_ds.capabilities.has_fraud_label and "fraud_label" in df.columns:
        y: pd.Series | None = df["fraud_label"].copy()
    else:
        y = None
    return X, y


# ---------------------------------------------------------------------------
# Phase 2 PaySim-compatible functions (preserved unchanged in behavior)
# ---------------------------------------------------------------------------


def _add_strictly_past_paysim_features(
    df: pd.DataFrame,
    entity_col: str,
    prefix: str,
) -> pd.DataFrame:
    grouped = df.groupby(entity_col, sort=False, observed=True)
    prior_tx_count = grouped.cumcount().astype(np.int32)
    prior_total_amount = (grouped["amount"].cumsum() - df["amount"]).astype(np.float64)
    prev_step = grouped["step"].shift(1)
    hours_since_prev_tx = (df["step"] - prev_step).astype(np.float32)

    df[f"{prefix}_prior_tx_count"] = prior_tx_count
    df[f"{prefix}_prior_total_amount"] = prior_total_amount
    df[f"{prefix}_has_prior_tx"] = (prior_tx_count > 0).astype(np.int8)
    df[f"{prefix}_hours_since_prev_tx"] = hours_since_prev_tx.fillna(-1.0).astype(np.float32)
    df[f"{prefix}_same_step_as_prev"] = (
        (hours_since_prev_tx == 0).fillna(False).astype(np.int8)
    )
    return df


def engineer_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build PaySim feature DataFrame (preserved for Phase 2 backwards compatibility)."""
    if not isinstance(cleaned_df, pd.DataFrame):
        raise TypeError("cleaned_df must be a pandas DataFrame.")

    required = {
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "nameDest",
        "oldbalanceDest",
        "isFraud",
        "isFlaggedFraud",
    }
    missing = sorted(required - set(cleaned_df.columns))
    if missing:
        raise ValueError(f"Cleaned DataFrame is missing required columns: {missing}")

    df = cleaned_df.copy()
    if "source_row_id" not in df.columns:
        df["source_row_id"] = np.arange(len(df), dtype=np.int64)

    df = df.sort_values(["step", "source_row_id"], kind="mergesort").reset_index(drop=True)

    hour_of_day = (df["step"] % 24).astype(np.int8)
    day_index = (df["step"] // 24).astype(np.int16)
    df["hour_of_day"] = hour_of_day
    df["day_index"] = day_index
    angle = (2.0 * np.pi * hour_of_day.astype(np.float64)) / 24.0
    df["hour_sin"] = np.sin(angle).astype(np.float32)
    df["hour_cos"] = np.cos(angle).astype(np.float32)

    df["log1p_amount"] = np.log1p(df["amount"].astype(np.float64)).astype(np.float64)
    old_orig = df["oldbalanceOrg"].astype(np.float64)
    old_dest = df["oldbalanceDest"].astype(np.float64)
    amount = df["amount"].astype(np.float64)

    df["orig_balance_zero_before"] = (old_orig == 0).astype(np.int8)
    df["dest_balance_zero_before"] = (old_dest == 0).astype(np.int8)
    df["exceeds_old_orig_balance"] = (amount > old_orig).astype(np.int8)
    df["amount_to_old_orig_ratio"] = np.where(old_orig > 0, amount / old_orig, -1.0).astype(
        np.float64
    )
    df["amount_to_old_dest_ratio"] = np.where(old_dest > 0, amount / old_dest, -1.0).astype(
        np.float64
    )

    if "is_orig_merchant" not in df.columns:
        df["is_orig_merchant"] = (
            df["nameOrig"].astype("string").str.startswith("M").fillna(False).astype(np.int8)
        )
    if "is_dest_merchant" not in df.columns:
        df["is_dest_merchant"] = (
            df["nameDest"].astype("string").str.startswith("M").fillna(False).astype(np.int8)
        )
    if "is_zero_amount" not in df.columns:
        df["is_zero_amount"] = (amount == 0).astype(np.int8)

    type_str = df["type"].astype("string").str.strip().str.upper()
    for category in TYPE_CATEGORIES:
        df[f"type_{category}"] = (type_str == category).astype(np.int8)

    df = _add_strictly_past_paysim_features(df, entity_col="nameOrig", prefix="orig")
    df = _add_strictly_past_paysim_features(df, entity_col="nameDest", prefix="dest")
    return df


def get_predictive_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return allowed PaySim predictive feature columns (Phase 2 backwards compatibility)."""
    blocked = set(EXCLUDED_LEAKAGE_COLUMNS) | set(IDENTIFIER_COLUMNS) | set(AUDIT_COLUMNS)
    blocked.add("type")
    return [col for col in df.columns if col not in blocked]


def build_feature_matrix(
    engineered_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract PaySim feature matrix ``X`` and target ``y`` (Phase 2 compatibility)."""
    feature_columns = get_predictive_feature_columns(engineered_df)
    forbidden = set(EXCLUDED_LEAKAGE_COLUMNS) | set(IDENTIFIER_COLUMNS) | set(AUDIT_COLUMNS)
    leaked = sorted(forbidden & set(feature_columns))
    if leaked:
        raise ValueError(f"Leakage guard triggered; forbidden columns in X: {leaked}")

    X = engineered_df.loc[:, feature_columns].copy()
    y = engineered_df[TARGET_COLUMN].astype(np.int8).copy()
    return X, y
