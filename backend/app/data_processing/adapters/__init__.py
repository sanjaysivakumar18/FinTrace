"""Dataset adapter package isolating source-specific rules from the core pipeline."""

from app.data_processing.adapters.base import DatasetAdapter
from app.data_processing.adapters.generic import GenericConfigAdapter
from app.data_processing.adapters.paysim import PaySimAdapter, get_paysim_mapping_config
from app.data_processing.adapters.registry import (
    get_adapter,
    list_registered_adapters,
    register_adapter,
)

__all__ = [
    "DatasetAdapter",
    "GenericConfigAdapter",
    "PaySimAdapter",
    "get_adapter",
    "get_paysim_mapping_config",
    "list_registered_adapters",
    "register_adapter",
]

