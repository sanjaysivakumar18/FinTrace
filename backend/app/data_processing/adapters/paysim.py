"""PaySim-specific dataset adapter.

All PaySim assumptions (11 column names, 5 transaction types, M*/C* account prefixes,
hourly step unit, and PaySim leakage columns) are isolated inside this adapter.
"""

from __future__ import annotations

from typing import Final

import pandas as pd

from app.data_processing.adapters.base import (
    DatasetAdapter,
    apply_mapping_config,
    build_canonical_dataset,
)
from app.data_processing.canonical_schema import (
    DEFAULT_MIN_GRAPH_ID_COVERAGE,
    CanonicalDataset,
)
from app.data_processing.mapping_config import DatasetMappingConfig

PAYSIM_ALLOWED_TYPES: Final[tuple[str, ...]] = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)

PAYSIM_COLUMN_MAP: Final[dict[str, str]] = {
    "time_step": "step",
    "transaction_type": "type",
    "amount": "amount",
    "origin_account_id": "nameOrig",
    "origin_balance_before": "oldbalanceOrg",
    "post_tx_origin_balance": "newbalanceOrig",
    "destination_account_id": "nameDest",
    "destination_balance_before": "oldbalanceDest",
    "post_tx_destination_balance": "newbalanceDest",
    "fraud_label": "isFraud",
    "rule_flag": "isFlaggedFraud",
}


def get_paysim_mapping_config(
    *,
    min_graph_id_coverage: float = DEFAULT_MIN_GRAPH_ID_COVERAGE,
) -> DatasetMappingConfig:
    """Return the explicit mapping config for the PaySim dataset."""
    return DatasetMappingConfig(
        dataset_name="paysim",
        confirmed=True,
        column_map=dict(PAYSIM_COLUMN_MAP),
        time_unit="hour",
        amount_unit="local_currency_unspecified",
        default_currency=None,
        allow_negative_amount=False,
        min_graph_id_coverage=min_graph_id_coverage,
        allowed_transaction_types=list(PAYSIM_ALLOWED_TYPES),
        description=(
            "PaySim synthetic mobile-money transactions (Lopez-Rojas et al., 2016). "
            "newbalanceOrig, newbalanceDest, and isFlaggedFraud are quarantined from "
            "predictive features."
        ),
    )


def _derive_paysim_account_type(series: pd.Series) -> pd.Series:
    """Translate PaySim C*/M* account ID prefixes into canonical account types."""
    normalized = series.astype("string").str.strip()
    result = pd.Series("unknown", index=series.index, dtype="string")
    result = result.mask(normalized.str.startswith("C").fillna(False), "customer")
    result = result.mask(normalized.str.startswith("M").fillna(False), "merchant")
    result = result.mask(normalized.isna() | (normalized == ""), pd.NA)
    return result


class PaySimAdapter(DatasetAdapter):
    """Adapter translating raw PaySim records into FraudMind's canonical schema."""

    name = "paysim"

    def __init__(self, *, min_graph_id_coverage: float = DEFAULT_MIN_GRAPH_ID_COVERAGE) -> None:
        self.config = get_paysim_mapping_config(
            min_graph_id_coverage=min_graph_id_coverage
        )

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
        # PaySim-specific derivation lives here, NOT in the generic core pipeline.
        if "origin_account_id" in canonical_df.columns:
            canonical_df["origin_account_type"] = _derive_paysim_account_type(
                canonical_df["origin_account_id"]
            )
        if "destination_account_id" in canonical_df.columns:
            canonical_df["destination_account_type"] = _derive_paysim_account_type(
                canonical_df["destination_account_id"]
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

