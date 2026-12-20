"""Registry for built-in and custom FraudMind dataset adapters."""

from __future__ import annotations

from collections.abc import Callable

from app.data_processing.adapters.base import DatasetAdapter
from app.data_processing.adapters.paysim import PaySimAdapter

AdapterFactory = Callable[[], DatasetAdapter]

_ADAPTER_REGISTRY: dict[str, AdapterFactory] = {
    "paysim": PaySimAdapter,
}


def register_adapter(name: str, factory: AdapterFactory) -> None:
    """Register a custom DatasetAdapter factory under a lowercase name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Adapter name must be non-empty.")
    _ADAPTER_REGISTRY[key] = factory


def list_registered_adapters() -> list[str]:
    """Return sorted names of all registered built-in and custom adapters."""
    return sorted(_ADAPTER_REGISTRY.keys())


def get_adapter(name: str) -> DatasetAdapter:
    """Instantiate a registered adapter by name."""
    key = name.strip().lower()
    if key not in _ADAPTER_REGISTRY:
        available = ", ".join(list_registered_adapters())
        raise ValueError(
            f"Unknown dataset adapter '{name}'. Registered adapters: {available}. "
            f"For custom datasets, provide an explicit confirmed JSON mapping config."
        )
    return _ADAPTER_REGISTRY[key]()

