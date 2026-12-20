"""Reproducible CLI pipeline supporting canonical adapters and Phase 2 PaySim mode."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from app.data_processing.adapters.generic import GenericConfigAdapter
from app.data_processing.adapters.registry import get_adapter, list_registered_adapters
from app.data_processing.data_cleaner import clean_canonical, clean_dataset
from app.data_processing.data_validation import validate_canonical, validate_dataset
from app.data_processing.dataset_loader import (
    DEFAULT_RAW_DATASET_PATH,
    DatasetNotFoundError,
    compute_sha256,
    load_raw_dataset,
    load_tabular_file,
)
from app.data_processing.feature_engineering import (
    EXCLUDED_LEAKAGE_COLUMNS,
    IDENTIFIER_COLUMNS,
    TARGET_COLUMN,
    engineer_canonical_features,
    engineer_features,
    get_canonical_predictive_columns,
    get_predictive_feature_columns,
)
from app.data_processing.mapping_config import load_mapping_config
from app.data_processing.schema_inspector import inspect_dataset_schema

DEFAULT_PROCESSED_DIR: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "processed"
)


def run_canonical_pipeline(
    raw_path: str | Path,
    output_dir: str | Path = DEFAULT_PROCESSED_DIR,
    *,
    adapter_name: str | None = None,
    mapping_config_path: str | Path | None = None,
    nrows: int | None = None,
    drop_duplicates: bool = True,
) -> dict[str, Any]:
    """Run load -> adapt -> validate -> clean -> engineer features -> save Parquet + manifest.

    Exactly one of ``adapter_name`` or ``mapping_config_path`` is required so column
    semantics are never guessed silently.
    """
    if bool(adapter_name) == bool(mapping_config_path):
        raise ValueError(
            "Provide exactly one of adapter_name or mapping_config_path "
            "(never guess column mappings automatically)."
        )

    raw_file = Path(raw_path)
    out_dir = Path(output_dir)

    raw_df = load_tabular_file(raw_file, nrows=nrows)
    raw_sha256 = compute_sha256(raw_file)

    if mapping_config_path is not None:
        config = load_mapping_config(mapping_config_path)
        adapter = GenericConfigAdapter(config)
    else:
        assert adapter_name is not None
        adapter = get_adapter(adapter_name)

    canonical_ds = adapter.adapt(raw_df, source_path=str(raw_file.resolve()))
    validation_report = validate_canonical(canonical_ds)

    cleaned_ds, cleaning_summary = clean_canonical(
        canonical_ds, drop_duplicates=drop_duplicates
    )
    engineered_ds = engineer_canonical_features(cleaned_ds)
    predictive_columns = get_canonical_predictive_columns(engineered_ds)

    dataset_slug = "".join(
        ch if ch.isalnum() or ch in {"_", "-"} else "_"
        for ch in engineered_ds.capabilities.dataset_name.lower()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = out_dir / f"{dataset_slug}_cleaned.parquet"
    engineered_path = out_dir / f"{dataset_slug}_features.parquet"
    validation_path = out_dir / f"{dataset_slug}_validation_report.json"
    manifest_path = out_dir / f"{dataset_slug}_manifest.json"

    cleaned_ds.df.to_parquet(cleaned_path, index=False)
    engineered_ds.df.to_parquet(engineered_path, index=False)
    validation_path.write_text(
        json.dumps(validation_report.to_dict(), indent=2),
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_mode": "canonical",
        "dataset_name": engineered_ds.capabilities.dataset_name,
        "adapter_name": engineered_ds.capabilities.adapter_name,
        "raw_dataset_path": str(raw_file.resolve()),
        "raw_dataset_sha256": raw_sha256,
        "sampled_nrows": nrows,
        "source_column_map": engineered_ds.source_column_map,
        "capabilities": engineered_ds.capabilities.to_dict(),
        "validation_is_valid": validation_report.is_valid,
        "cleaning_summary": cleaning_summary.to_dict(),
        "predictive_feature_columns": predictive_columns,
        "artifacts": {
            "cleaned_parquet": str(cleaned_path.resolve()),
            "features_parquet": str(engineered_path.resolve()),
            "validation_report_json": str(validation_path.resolve()),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_pipeline(
    raw_path: str | Path = DEFAULT_RAW_DATASET_PATH,
    output_dir: str | Path = DEFAULT_PROCESSED_DIR,
    *,
    nrows: int | None = None,
    drop_duplicates: bool = True,
) -> dict[str, Any]:
    """Run the Phase 2 PaySim-specific pipeline (preserved for backwards compatibility)."""
    raw_file = Path(raw_path)
    out_dir = Path(output_dir)

    raw_df = load_raw_dataset(raw_file, nrows=nrows)
    raw_sha256 = compute_sha256(raw_file)
    validation_report = validate_dataset(raw_df)

    cleaned_df, cleaning_summary = clean_dataset(raw_df, drop_duplicates=drop_duplicates)
    engineered_df = engineer_features(cleaned_df)
    feature_columns = get_predictive_feature_columns(engineered_df)

    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = out_dir / "paysim_cleaned.parquet"
    engineered_path = out_dir / "paysim_features.parquet"
    validation_path = out_dir / "validation_report.json"
    manifest_path = out_dir / "pipeline_manifest.json"

    cleaned_df.to_parquet(cleaned_path, index=False)
    engineered_df.to_parquet(engineered_path, index=False)
    validation_path.write_text(
        json.dumps(validation_report.to_dict(), indent=2),
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dataset_path": str(raw_file.resolve()),
        "raw_dataset_sha256": raw_sha256,
        "sampled_nrows": nrows,
        "validation_is_valid": validation_report.is_valid,
        "cleaning_summary": cleaning_summary.to_dict(),
        "target_column": TARGET_COLUMN,
        "excluded_leakage_columns": list(EXCLUDED_LEAKAGE_COLUMNS),
        "identifier_columns": list(IDENTIFIER_COLUMNS),
        "predictive_feature_columns": feature_columns,
        "artifacts": {
            "cleaned_parquet": str(cleaned_path.resolve()),
            "features_parquet": str(engineered_path.resolve()),
            "validation_report_json": str(validation_path.resolve()),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run FraudMind data inspection or canonical/PaySim preprocessing."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_DATASET_PATH,
        help="Path to the unmodified raw dataset file (CSV/TSV/Parquet/JSON/JSONL).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory where processed Parquet files and reports are written.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help=f"Registered dataset adapter ({', '.join(list_registered_adapters())}).",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="Path to an explicit, confirmed JSON mapping config for custom datasets.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Inspect schema and suggest unconfirmed candidate mappings without running pipeline.",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional row limit for smoke testing on a subset of the raw file.",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Retain exact duplicate rows instead of dropping them during cleaning.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.inspect_only:
            raw_df = load_tabular_file(args.raw_path, nrows=args.nrows)
            report = inspect_dataset_schema(raw_df)
            print(json.dumps(report.to_dict(), indent=2, default=str))
            return 0

        if args.adapter or args.mapping:
            manifest = run_canonical_pipeline(
                raw_path=args.raw_path,
                output_dir=args.output_dir,
                adapter_name=args.adapter,
                mapping_config_path=args.mapping,
                nrows=args.nrows,
                drop_duplicates=not args.keep_duplicates,
            )
            caps = manifest["capabilities"]
            print("Canonical data pipeline completed successfully.")
            print(f"  Dataset:          {manifest['dataset_name']} ({manifest['adapter_name']})")
            print(f"  Cleaned rows:     {manifest['cleaning_summary']['output_rows']}")
            print(f"  Feature count:    {len(manifest['predictive_feature_columns'])}")
            print(f"  Recommended mode: {caps['recommended_mode']}")
            print(f"  Graph eligible:   {caps['can_run_graph_analysis']}")
            print(f"  Output dir:       {args.output_dir}")
            return 0

        # Default preserves Phase 2 PaySim-only behavior when no adapter/mapping is specified.
        manifest = run_pipeline(
            raw_path=args.raw_path,
            output_dir=args.output_dir,
            nrows=args.nrows,
            drop_duplicates=not args.keep_duplicates,
        )
    except DatasetNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive CLI reporting
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 2 pipeline completed successfully.")
    print(f"  Cleaned rows:  {manifest['cleaning_summary']['output_rows']}")
    print(f"  Feature count: {len(manifest['predictive_feature_columns'])}")
    print(f"  Output dir:    {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
