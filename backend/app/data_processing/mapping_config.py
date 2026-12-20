"""Explicit, JSON-based dataset mapping configuration (stdlib json only).

Mapping configs prevent silent guessing: every column mapping must be explicitly
declared and marked ``"confirmed": true`` before the pipeline will execute.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.data_processing.canonical_schema import (
    ALL_CANONICAL_COLUMNS,
    DEFAULT_MIN_GRAPH_ID_COVERAGE,
    TimeUnit,
)

_VALID_TIME_UNITS: frozenset[str] = frozenset(
    {"second", "minute", "hour", "day", "timestamp", "none"}
)


@dataclass
class DatasetMappingConfig:
    """Explicit column-mapping and semantic policy for any transaction dataset."""

    dataset_name: str
    confirmed: bool
    # Maps canonical field name -> source dataset column name.
    column_map: dict[str, str]
    time_unit: TimeUnit = "none"
    amount_unit: str = "unspecified"
    default_currency: str | None = None
    allow_negative_amount: bool = False
    min_graph_id_coverage: float = DEFAULT_MIN_GRAPH_ID_COVERAGE
    allowed_transaction_types: list[str] | None = None
    # Source columns explicitly allow-listed as dataset-specific features (stored as ext_*).
    explicit_extra_features: list[str] = field(default_factory=list)
    # Source columns explicitly flagged as leakage / post-transaction and quarantined.
    explicit_leakage_exclusions: list[str] = field(default_factory=list)
    # Optional rule for deriving account_type (left blank unless dataset adapter sets it).
    description: str = ""

    def validate(self, available_columns: list[str] | None = None) -> None:
        """Validate config structure, confirmation flag, conflicts, and column presence."""
        if not self.dataset_name or not self.dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string.")

        if self.confirmed is not True:
            raise ValueError(
                "Dataset mapping config is not confirmed ('confirmed': true required). "
                "FraudMind never applies unconfirmed or guessed column mappings automatically."
            )

        if self.time_unit not in _VALID_TIME_UNITS:
            raise ValueError(
                f"Invalid time_unit '{self.time_unit}'. Expected one of: {sorted(_VALID_TIME_UNITS)}."
            )

        if not (0.0 <= self.min_graph_id_coverage <= 1.0):
            raise ValueError("min_graph_id_coverage must be between 0.0 and 1.0.")

        if "amount" not in self.column_map or not self.column_map["amount"]:
            raise ValueError(
                "Mapping config must explicitly map the required canonical field 'amount'."
            )

        unknown_targets = sorted(set(self.column_map.keys()) - set(ALL_CANONICAL_COLUMNS))
        if unknown_targets:
            raise ValueError(
                f"Unknown canonical target field(s) in column_map: {unknown_targets}. "
                f"Use explicit_extra_features for dataset-specific columns."
            )

        # Prevent mapping the same source column to two different canonical fields silently.
        seen_sources: dict[str, str] = {}
        for canonical_col, source_col in self.column_map.items():
            if not source_col or not isinstance(source_col, str):
                raise ValueError(
                    f"Source column mapped to '{canonical_col}' must be a non-empty string."
                )
            if source_col in seen_sources:
                raise ValueError(
                    f"Conflicting mapping: source column '{source_col}' is mapped to both "
                    f"'{seen_sources[source_col]}' and '{canonical_col}'."
                )
            seen_sources[source_col] = canonical_col

        overlap_extra_leakage = sorted(
            set(self.explicit_extra_features) & set(self.explicit_leakage_exclusions)
        )
        if overlap_extra_leakage:
            raise ValueError(
                f"Column(s) cannot appear in both explicit_extra_features and "
                f"explicit_leakage_exclusions: {overlap_extra_leakage}"
            )

        overlap_extra_mapped = sorted(
            set(self.explicit_extra_features) & set(self.column_map.values())
        )
        if overlap_extra_mapped:
            raise ValueError(
                f"Source column(s) already mapped in column_map should not be duplicated "
                f"in explicit_extra_features: {overlap_extra_mapped}"
            )

        if available_columns is not None:
            available_set = set(available_columns)
            missing_mapped = [
                f"{canonical}->{source}"
                for canonical, source in self.column_map.items()
                if source not in available_set
            ]
            if missing_mapped:
                raise ValueError(
                    f"Mapped source column(s) not found in dataset: {missing_mapped}"
                )

            missing_extra = sorted(set(self.explicit_extra_features) - available_set)
            if missing_extra:
                raise ValueError(
                    f"explicit_extra_features column(s) not found in dataset: {missing_extra}"
                )

            missing_leakage = sorted(set(self.explicit_leakage_exclusions) - available_set)
            if missing_leakage:
                raise ValueError(
                    f"explicit_leakage_exclusions column(s) not found in dataset: {missing_leakage}"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_mapping_config(path: str | Path) -> DatasetMappingConfig:
    """Load and structurally validate an explicit JSON mapping configuration."""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Mapping config file not found at: {config_path}")

    raw_data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError("Mapping config JSON must be an object.")

    allowed_keys = {
        "dataset_name",
        "confirmed",
        "column_map",
        "time_unit",
        "amount_unit",
        "default_currency",
        "allow_negative_amount",
        "min_graph_id_coverage",
        "allowed_transaction_types",
        "explicit_extra_features",
        "explicit_leakage_exclusions",
        "description",
    }
    unknown_keys = sorted(set(raw_data.keys()) - allowed_keys)
    if unknown_keys:
        raise ValueError(f"Unknown keys in mapping config JSON: {unknown_keys}")

    if "dataset_name" not in raw_data or "column_map" not in raw_data:
        raise ValueError("Mapping config JSON must include 'dataset_name' and 'column_map'.")

    config = DatasetMappingConfig(
        dataset_name=raw_data["dataset_name"],
        confirmed=raw_data.get("confirmed") is True,
        column_map=dict(raw_data["column_map"]),
        time_unit=raw_data.get("time_unit", "none"),
        amount_unit=raw_data.get("amount_unit", "unspecified"),
        default_currency=raw_data.get("default_currency"),
        allow_negative_amount=bool(raw_data.get("allow_negative_amount", False)),
        min_graph_id_coverage=float(
            raw_data.get("min_graph_id_coverage", DEFAULT_MIN_GRAPH_ID_COVERAGE)
        ),
        allowed_transaction_types=raw_data.get("allowed_transaction_types"),
        explicit_extra_features=list(raw_data.get("explicit_extra_features", [])),
        explicit_leakage_exclusions=list(raw_data.get("explicit_leakage_exclusions", [])),
        description=str(raw_data.get("description", "")),
    )
    config.validate()
    return config

