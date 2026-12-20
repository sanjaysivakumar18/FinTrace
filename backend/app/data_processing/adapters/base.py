"""Base adapter contract and shared mapping execution logic."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from app.data_processing.canonical_schema import (
    EXTRA_FEATURE_PREFIX,
    CanonicalDataset,
    compute_capabilities,
)
from app.data_processing.mapping_config import DatasetMappingConfig


class DatasetAdapter(ABC):
    """Abstract interface translating a source dataset into CanonicalDataset."""

    name: str

    @abstractmethod
    def adapt(
        self,
        raw_df: pd.DataFrame,
        *,
        source_path: str | None = None,
    ) -> CanonicalDataset:
        """Transform a raw DataFrame into a validated CanonicalDataset copy."""


def apply_mapping_config(
    raw_df: pd.DataFrame,
    config: DatasetMappingConfig,
    *,
    adapter_name: str,
    source_path: str | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Apply an explicit confirmed mapping config to produce a canonical DataFrame.

    Never mutates ``raw_df``. Returns ``(canonical_df, extra_feature_cols, quarantined_extra_cols)``.
    """
    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError("raw_df must be a pandas DataFrame.")

    config.validate(available_columns=list(raw_df.columns))

    canonical_df = pd.DataFrame(index=raw_df.index)
    canonical_df["source_row_id"] = np.arange(len(raw_df), dtype=np.int64)

    for canonical_col, source_col in config.column_map.items():
        canonical_df[canonical_col] = raw_df[source_col].copy()

    # Ensure timestamp column is parsed to UTC datetime when explicitly mapped.
    if "timestamp" in canonical_df.columns:
        canonical_df["timestamp"] = pd.to_datetime(
            canonical_df["timestamp"], errors="coerce", utc=True
        )

    # Explicitly allow-listed extra dataset-specific features get the ext_ namespace.
    extra_cols: list[str] = []
    for source_col in config.explicit_extra_features:
        target_name = (
            source_col
            if source_col.startswith(EXTRA_FEATURE_PREFIX)
            else f"{EXTRA_FEATURE_PREFIX}{source_col}"
        )
        canonical_df[target_name] = raw_df[source_col].copy()
        extra_cols.append(target_name)

    # Explicitly excluded leakage columns are quarantined under quarantined_ if unmapped.
    quarantined_extra_cols: list[str] = []
    mapped_sources = set(config.column_map.values())
    for source_col in config.explicit_leakage_exclusions:
        if source_col not in mapped_sources:
            q_name = f"quarantined_{source_col}"
            canonical_df[q_name] = raw_df[source_col].copy()
            quarantined_extra_cols.append(q_name)

    return canonical_df.reset_index(drop=True), extra_cols, quarantined_extra_cols


def build_canonical_dataset(
    raw_df: pd.DataFrame,
    config: DatasetMappingConfig,
    *,
    adapter_name: str,
    source_path: str | None = None,
    derived_df: pd.DataFrame | None = None,
    extra_cols: list[str] | None = None,
    quarantined_extra_cols: list[str] | None = None,
) -> CanonicalDataset:
    """Construct a CanonicalDataset with freshly computed capabilities."""
    df = derived_df if derived_df is not None else raw_df
    allowed_types = (
        frozenset(t.strip().upper() for t in config.allowed_transaction_types)
        if config.allowed_transaction_types
        else None
    )
    capabilities = compute_capabilities(
        df,
        dataset_name=config.dataset_name,
        adapter_name=adapter_name,
        time_unit=config.time_unit,
        amount_unit=config.amount_unit,
        default_currency=config.default_currency,
        allow_negative_amount=config.allow_negative_amount,
        min_graph_id_coverage=config.min_graph_id_coverage,
        extra_feature_columns=extra_cols,
        additional_quarantined_columns=quarantined_extra_cols,
    )
    return CanonicalDataset(
        df=df,
        capabilities=capabilities,
        allowed_transaction_types=allowed_types,
        source_column_map=dict(config.column_map),
        source_path=source_path,
    )

