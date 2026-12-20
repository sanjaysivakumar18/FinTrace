"""Feature contract enforcement and memory-conscious loading for the ML engine.

Guarantees dataset independence: ``ml_engine`` never references PaySim column names or
assumptions directly. Every training and inference call validates against a serialized
``FeatureContract`` derived from a Phase 2 canonical manifest.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from app.data_processing.canonical_schema import (
    CANONICAL_AUDIT_COLUMNS,
    CANONICAL_IDENTIFIER_COLUMNS,
    QUARANTINED_CANONICAL_COLUMNS,
)

# Monotonic clock/index columns retained for chronological splitting & ordering only.
MONOTONIC_TIME_COLUMNS: Final[tuple[str, ...]] = ("time_step", "day_index")

# Prefixes for account-history features whose values depend on intra-step row ordering
# when a dataset lacks sub-period wall-clock timestamps.
HISTORY_FEATURE_PREFIXES: Final[tuple[str, ...]] = (
    "orig_prior_",
    "orig_has_prior_",
    "orig_time_since_",
    "orig_same_time_",
    "dest_prior_",
    "dest_has_prior_",
    "dest_time_since_",
    "dest_same_time_",
)

NON_PREDICTIVE_METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp",
    "transaction_type",
    "currency",
    "origin_account_type",
    "destination_account_type",
)


def _is_history_feature(col_name: str) -> bool:
    return col_name.startswith(HISTORY_FEATURE_PREFIXES)


@dataclass
class FeatureContract:
    """Immutable schema & leakage contract locked at training time."""

    dataset_name: str
    adapter_name: str
    feature_columns: list[str]
    target_column: str | None
    time_column: str | None
    time_unit: str
    amount_unit: str
    default_currency: str | None
    has_currency_column: bool
    allow_negative_amount: bool
    exclude_monotonic_time: bool
    exclude_same_time_history: bool
    excluded_quarantined_columns: list[str] = field(default_factory=list)
    excluded_monotonic_columns: list[str] = field(default_factory=list)
    excluded_ambiguous_history_columns: list[str] = field(default_factory=list)
    recommended_mode: str = "profiling_only"
    source_manifest_path: str | None = None
    source_features_parquet: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureContract:
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> FeatureContract:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate_inference_frame(
        self,
        df: pd.DataFrame,
        *,
        currency: str | None = None,
        amount_unit: str | None = None,
    ) -> list[str]:
        """Validate incoming features match this contract; return non-fatal warnings."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")

        missing = [col for col in self.feature_columns if col not in df.columns]
        if missing:
            raise ValueError(
                f"Inference DataFrame violates FeatureContract for '{self.dataset_name}'; "
                f"missing required feature column(s): {missing}"
            )

        non_numeric: list[str] = []
        for col in self.feature_columns:
            if not (
                pd.api.types.is_numeric_dtype(df[col])
                or pd.api.types.is_bool_dtype(df[col])
            ):
                non_numeric.append(col)
        if non_numeric:
            raise ValueError(
                f"Inference DataFrame has non-numeric feature column(s): {non_numeric}"
            )

        warnings: list[str] = []
        extra_present = [col for col in df.columns if col not in self.feature_columns]
        if extra_present:
            warnings.append(
                f"Ignored {len(extra_present)} extra column(s) outside FeatureContract."
            )

        if (
            amount_unit is not None
            and self.amount_unit != "unspecified"
            and amount_unit != self.amount_unit
        ):
            raise ValueError(
                f"Amount unit mismatch: model expects '{self.amount_unit}', "
                f"received '{amount_unit}'."
            )
        if (
            currency is not None
            and self.default_currency is not None
            and currency.upper() != self.default_currency.upper()
        ):
            raise ValueError(
                f"Currency mismatch: model expects '{self.default_currency}', "
                f"received '{currency}'."
            )
        if currency is None and self.default_currency is None and not self.has_currency_column:
            warnings.append(
                "Dataset currency is unspecified; verify amount scale manually before "
                "interpreting scores across datasets."
            )
        return warnings


def build_feature_contract_from_manifest(
    manifest: dict[str, Any],
    *,
    manifest_path: str | Path | None = None,
    exclude_monotonic_time: bool = True,
    exclude_same_time_history: bool = True,
) -> FeatureContract:
    """Derive a leakage-safe FeatureContract from a Phase 2 canonical manifest."""
    if manifest.get("pipeline_mode") != "canonical":
        raise ValueError(
            "ML engine requires a Phase 2 canonical manifest (pipeline_mode='canonical'). "
            "Re-run data_processing.pipeline with --adapter or --mapping."
        )

    caps = manifest["capabilities"]
    candidate_features: list[str] = list(manifest["predictive_feature_columns"])
    time_unit = str(caps.get("time_unit", "none"))
    has_timestamp = bool(caps.get("has_timestamp", False))
    has_time_step = bool(caps.get("has_time_step", False))

    if has_timestamp:
        time_column: str | None = "timestamp"
    elif has_time_step:
        time_column = "time_step"
    else:
        time_column = None

    quarantined_set = (
        set(QUARANTINED_CANONICAL_COLUMNS)
        | set(CANONICAL_IDENTIFIER_COLUMNS)
        | set(CANONICAL_AUDIT_COLUMNS)
        | set(NON_PREDICTIVE_METADATA_COLUMNS)
        | set(caps.get("quarantined_leakage_columns", []))
    )

    selected: list[str] = []
    excluded_quarantined: list[str] = []
    excluded_monotonic: list[str] = []
    excluded_history: list[str] = []
    notes: list[str] = []

    has_subperiod_timestamps = has_timestamp and time_unit == "timestamp"

    for col in candidate_features:
        if col in quarantined_set or col.startswith("quarantined_"):
            excluded_quarantined.append(col)
            continue
        if exclude_monotonic_time and col in MONOTONIC_TIME_COLUMNS:
            excluded_monotonic.append(col)
            continue
        if exclude_same_time_history and not has_subperiod_timestamps and _is_history_feature(col):
            excluded_history.append(col)
            continue
        selected.append(col)

    if not selected:
        raise ValueError(
            "No usable predictive features remain after applying leakage, monotonic-time, "
            "and same-time-history exclusions."
        )

    if excluded_monotonic:
        notes.append(
            f"Excluded monotonic time index column(s) {excluded_monotonic} from predictive "
            "features; retained solely for chronological splitting and ordering."
        )
    if excluded_history:
        notes.append(
            f"Excluded {len(excluded_history)} account-history column(s) because time_unit="
            f"'{time_unit}' lacks sub-period timestamps and row order within the same step "
            "cannot be proven chronological."
        )
    elif not has_subperiod_timestamps and any(_is_history_feature(c) for c in selected):
        notes.append(
            "WARNING: Same-time account-history features are INCLUDED even though "
            f"time_unit='{time_unit}' lacks sub-period timestamps. Treat results as "
            "potentially sensitive to intra-step CSV row ordering."
        )

    target_column = (
        "fraud_label"
        if caps.get("has_fraud_label", False)
        and set(caps.get("fraud_label_distinct_values", [])) == {0, 1}
        else None
    )

    return FeatureContract(
        dataset_name=str(caps["dataset_name"]),
        adapter_name=str(caps["adapter_name"]),
        feature_columns=selected,
        target_column=target_column,
        time_column=time_column,
        time_unit=time_unit,
        amount_unit=str(caps.get("amount_unit", "unspecified")),
        default_currency=caps.get("default_currency"),
        has_currency_column=bool(caps.get("has_currency_column", False)),
        allow_negative_amount=bool(caps.get("allow_negative_amount", False)),
        exclude_monotonic_time=exclude_monotonic_time,
        exclude_same_time_history=exclude_same_time_history,
        excluded_quarantined_columns=sorted(
            set(excluded_quarantined) | set(caps.get("quarantined_leakage_columns", []))
        ),
        excluded_monotonic_columns=excluded_monotonic,
        excluded_ambiguous_history_columns=excluded_history,
        recommended_mode=str(caps.get("recommended_mode", "profiling_only")),
        source_manifest_path=str(Path(manifest_path).resolve()) if manifest_path else None,
        source_features_parquet=manifest.get("artifacts", {}).get("features_parquet"),
        notes=notes,
    )


def load_contract_projected_frame(
    contract: FeatureContract,
    *,
    features_parquet_path: str | Path | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load ONLY contract features, optional target, and optional time column from Parquet."""
    parquet_path = Path(features_parquet_path or contract.source_features_parquet or "")
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Features Parquet file not found at: {parquet_path}")

    needed: list[str] = list(contract.feature_columns)
    if contract.target_column and contract.target_column not in needed:
        needed.append(contract.target_column)
    if contract.time_column and contract.time_column not in needed:
        needed.append(contract.time_column)

    df = pd.read_parquet(parquet_path, columns=needed)
    if nrows is not None:
        if nrows <= 0:
            raise ValueError("nrows must be positive when provided.")
        df = df.head(nrows).copy()

    # Downcast numeric predictive columns to float32 to cut memory footprint in half on M4.
    for col in contract.feature_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    if contract.target_column and contract.target_column in df.columns:
        df[contract.target_column] = (
            pd.to_numeric(df[contract.target_column], errors="coerce").astype(np.int8)
        )
    return df


def to_float32_matrix(df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    """Extract a contiguous float32 feature matrix strictly matching column order."""
    return df.loc[:, feature_columns].to_numpy(dtype=np.float32, copy=True)

