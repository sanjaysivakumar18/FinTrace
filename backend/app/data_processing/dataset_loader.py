"""Format-agnostic and PaySim-compatible dataset loading utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final

import pandas as pd

EXPECTED_PAYSIM_FILENAME: Final[str] = "PS_20174392719_1491204439457_log.csv"
DEFAULT_RAW_DATASET_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "raw" / EXPECTED_PAYSIM_FILENAME
)
KAGGLE_DATASET_URL: Final[str] = "https://www.kaggle.com/datasets/ealaxi/paysim1"

SUPPORTED_TABULAR_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".csv", ".tsv", ".parquet", ".json", ".jsonl"}
)

REQUIRED_RAW_COLUMNS: Final[tuple[str, ...]] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)

PAYSIM_RAW_DTYPES: Final[dict[str, str]] = {
    "type": "string",
    "nameOrig": "string",
    "nameDest": "string",
}

PAYSIM_NUMERIC_COLUMNS: Final[tuple[str, ...]] = (
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a required dataset file is not present on disk."""


def format_missing_dataset_message(
    dataset_path: Path, *, dataset_hint: str | None = None
) -> str:
    """Return clear instructions when a dataset (including PaySim) is absent."""
    if dataset_hint == "paysim" or dataset_path.name == EXPECTED_PAYSIM_FILENAME:
        return (
            f"PaySim dataset not found at: {dataset_path}\n"
            f"No data was loaded and no synthetic substitute or fake results were generated.\n"
            f"\n"
            f"Manual download steps:\n"
            f"  1. Visit {KAGGLE_DATASET_URL} and sign in to Kaggle.\n"
            f"  2. Download archive.zip and extract {EXPECTED_PAYSIM_FILENAME}.\n"
            f"  3. Place the unmodified CSV at:\n"
            f"       {DEFAULT_RAW_DATASET_PATH}\n"
        )
    return (
        f"Dataset file not found at: {dataset_path}\n"
        f"No data was loaded and no synthetic substitute or fake results were generated.\n"
    )


def ensure_dataset_exists(
    path: str | Path, *, dataset_hint: str | None = None
) -> Path:
    """Resolve and verify that a dataset file exists on disk."""
    dataset_path = Path(path).expanduser()
    if not dataset_path.is_file():
        raise DatasetNotFoundError(
            format_missing_dataset_message(dataset_path, dataset_hint=dataset_hint)
        )
    return dataset_path


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into memory."""
    file_path = ensure_dataset_exists(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_tabular_file(
    path: str | Path,
    *,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load a transaction dataset read-only from CSV, TSV, Parquet, JSON, or JSONL."""
    dataset_path = ensure_dataset_exists(path)

    if nrows is not None and nrows <= 0:
        raise ValueError("nrows must be a positive integer when provided.")

    suffix = dataset_path.suffix.lower()
    if suffix not in SUPPORTED_TABULAR_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_TABULAR_EXTENSIONS))
        raise ValueError(
            f"Unsupported dataset format '{suffix}'. Supported formats: {supported}"
        )

    if suffix == ".csv":
        return pd.read_csv(dataset_path, nrows=nrows, low_memory=False)
    if suffix == ".tsv":
        return pd.read_csv(dataset_path, sep="\t", nrows=nrows, low_memory=False)
    if suffix == ".parquet":
        df = pd.read_parquet(dataset_path)
        return df.head(nrows).copy() if nrows is not None else df
    if suffix == ".jsonl":
        df = pd.read_json(dataset_path, lines=True)
        return df.head(nrows).copy() if nrows is not None else df
    # .json (records / tabular JSON array or dict)
    df = pd.read_json(dataset_path)
    return df.head(nrows).copy() if nrows is not None else df


def load_raw_dataset(
    path: str | Path = DEFAULT_RAW_DATASET_PATH,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load the raw PaySim CSV read-only (preserved for Phase 2 backwards compatibility)."""
    dataset_path = ensure_dataset_exists(path, dataset_hint="paysim")

    if nrows is not None and nrows <= 0:
        raise ValueError("nrows must be a positive integer when provided.")

    if dataset_path.suffix.lower() != ".csv":
        raise ValueError(
            f"Expected a .csv file for raw dataset loading, got: {dataset_path.suffix}"
        )

    header_columns = list(pd.read_csv(dataset_path, nrows=0).columns)
    missing_columns = [col for col in REQUIRED_RAW_COLUMNS if col not in header_columns]
    if missing_columns:
        raise ValueError(
            f"Dataset at {dataset_path} is missing required columns: {missing_columns}"
        )

    return pd.read_csv(
        dataset_path,
        usecols=list(REQUIRED_RAW_COLUMNS),
        dtype=PAYSIM_RAW_DTYPES,
        nrows=nrows,
        low_memory=False,
    )


def load_processed_parquet(path: str | Path) -> pd.DataFrame:
    """Load a processed Parquet artifact produced by the Phase 2 pipeline."""
    parquet_path = Path(path).expanduser()
    if not parquet_path.is_file():
        raise DatasetNotFoundError(f"Processed Parquet file not found at: {parquet_path}")
    if parquet_path.suffix.lower() != ".parquet":
        raise ValueError(
            f"Expected a .parquet file for processed loading, got: {parquet_path.suffix}"
        )
    return pd.read_parquet(parquet_path)
