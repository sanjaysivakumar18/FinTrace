"""Config-driven generic adapter for arbitrary transaction datasets."""

from __future__ import annotations

import pandas as pd

from app.data_processing.adapters.base import (
    DatasetAdapter,
    apply_mapping_config,
    build_canonical_dataset,
)
from app.data_processing.canonical_schema import CanonicalDataset
from app.data_processing.mapping_config import DatasetMappingConfig


class GenericConfigAdapter(DatasetAdapter):
    """Adapts any dataset using an explicit, confirmed DatasetMappingConfig."""

    name = "generic_config"

    def __init__(self, config: DatasetMappingConfig) -> None:
        config.validate()
        self.config = config

    def adapt(
        self,
        raw_df: pd.DataFrame,
        *,
        source_path: str | None = None,
    ) -> CanonicalDataset:
        canonical_df, extra_cols, quarantined_extra_cols = apply_mapping_config(
            raw_df,
            self.config,
            adapter_name=self.name,
            source_path=source_path,
        )
        return build_canonical_dataset(
            raw_df,
            self.config,
            adapter_name=self.name,
            source_path=source_path,
            derived_df=canonical_df,
            extra_cols=extra_cols,
            quarantined_extra_cols=quarantined_extra_cols,
        )

