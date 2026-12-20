"""Isolated dataset workspace, upload safety guards, and aligned background job runner.

Reuses existing Phase 2 (canonical data processing), Phase 3 (ML engine),
Phase 4 (graph intelligence), and Phase 5 (SHAP explainability & risk scoring) directly.
"""

from __future__ import annotations

import json
import re
import resource
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import HTTPException, UploadFile, status

from app.config.settings import Settings
from app.data_processing.adapters.generic import GenericConfigAdapter
from app.data_processing.adapters.registry import get_adapter
from app.data_processing.canonical_schema import CanonicalDataset, DatasetCapabilities
from app.data_processing.data_cleaner import clean_canonical
from app.data_processing.data_validation import validate_canonical
from app.data_processing.dataset_loader import (
    SUPPORTED_TABULAR_EXTENSIONS,
    compute_sha256,
    load_tabular_file,
)
from app.data_processing.feature_engineering import (
    engineer_canonical_features,
    get_canonical_predictive_columns,
)
from app.data_processing.mapping_config import DatasetMappingConfig
from app.data_processing.schema_inspector import inspect_dataset_schema
from app.explainability.graph_explainer import GraphEvidenceLinker
from app.explainability.investigator import TransactionInvestigator
from app.graph_engine.analyzer import GraphIntelligenceEngine
from app.graph_engine.graph_builder import (
    DirectedTransactionGraph,
    aggregate_directed_edges,
    prepare_valid_edges,
)
from app.graph_engine.models import GraphConfig, GraphUnsupportedError
from app.ml_engine.artifacts import load_model_bundle
from app.ml_engine.predictor import FraudPredictor
from app.ml_engine.train import run_training
from app.services.monitoring_service import compute_model_monitoring

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024, 2)


def validate_safe_id(value: str, label: str = "id") -> str:
    """Reject path traversal characters and unexpected identifiers."""
    if not _SAFE_ID_RE.match(value):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label}: must match {_SAFE_ID_RE.pattern}",
        )
    return value


def resolve_contained_path(base_dir: Path, relative_path: str, label: str = "path") -> Path:
    """Ensure a user-supplied relative path resolves strictly inside ``base_dir``."""
    if not relative_path or relative_path.startswith(("/", "\\")) or ".." in Path(relative_path).parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label}: absolute paths and '..' segments are forbidden.",
        )
    base_resolved = base_dir.resolve()
    target = (base_resolved / relative_path).resolve()
    if not target.is_relative_to(base_resolved):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label}: resolved path escapes allowed directory.",
        )
    return target


_PAYSIM_REQUIRED_RAW_COLS: Final[frozenset[str]] = frozenset(
    {"step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest", "isFraud"}
)


def _is_paysim_columns(inspection_report: dict[str, Any] | None) -> bool:
    cols = {
        str(c["name"])
        for c in (inspection_report or {}).get("columns", [])
        if isinstance(c, dict) and "name" in c
    }
    return _PAYSIM_REQUIRED_RAW_COLS.issubset(cols)


def _derive_analysis_mode(ml_model_name: str | None, graph_available: bool) -> str:
    if ml_model_name and graph_available:
        return "ml_and_graph"
    if ml_model_name:
        return "ml_only"
    if graph_available:
        return "graph_only"
    return "profiling_only"


def _build_mapping_config_from_dict(raw_data: dict[str, Any]) -> DatasetMappingConfig:
    if not isinstance(raw_data, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="mapping_config must be a JSON object.",
        )
    if "dataset_name" not in raw_data or "column_map" not in raw_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="mapping_config must contain 'dataset_name' and 'column_map'.",
        )
    if not isinstance(raw_data["column_map"], dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="mapping_config.column_map must be a JSON object.",
        )
    try:
        cfg = DatasetMappingConfig(
            dataset_name=str(raw_data["dataset_name"]),
            confirmed=raw_data.get("confirmed") is True,
            column_map=dict(raw_data["column_map"]),
            time_unit=raw_data.get("time_unit", "none"),
            amount_unit=raw_data.get("amount_unit", "unspecified"),
            default_currency=raw_data.get("default_currency"),
            allow_negative_amount=bool(raw_data.get("allow_negative_amount", False)),
            min_graph_id_coverage=float(raw_data.get("min_graph_id_coverage", 0.50)),
            allowed_transaction_types=raw_data.get("allowed_transaction_types"),
            explicit_extra_features=list(raw_data.get("explicit_extra_features", [])),
            explicit_leakage_exclusions=list(raw_data.get("explicit_leakage_exclusions", [])),
            description=str(raw_data.get("description", "")),
        )
        cfg.validate()
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return cfg


def _resolve_adapter(adapter_name: str | None, mapping_config: dict[str, Any] | None):
    if bool(adapter_name) == bool(mapping_config):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide exactly one of 'adapter_name' or 'mapping_config'.",
        )
    if mapping_config is not None:
        return GenericConfigAdapter(_build_mapping_config_from_dict(mapping_config))
    assert adapter_name is not None
    try:
        return get_adapter(adapter_name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


class WorkspaceService:
    """Manages isolated datasets, saved models, and background analysis jobs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.workspace_root = Path(settings.api_workspace_dir).resolve()
        self.datasets_dir = self.workspace_root / "datasets"
        self.jobs_dir = self.workspace_root / "jobs"
        self.models_root = Path(settings.models_dir).resolve()
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._graph_cache: dict[str, Any] = {}

    def dataset_dir(self, dataset_id: str) -> Path:
        safe_id = validate_safe_id(dataset_id, "dataset_id")
        target = (self.datasets_dir / safe_id).resolve()
        if not target.is_relative_to(self.datasets_dir.resolve()):
            raise HTTPException(status_code=400, detail="Invalid dataset path.")
        if not target.is_dir():
            raise HTTPException(status_code=404, detail=f"Dataset '{safe_id}' not found.")
        return target

    def load_metadata(self, dataset_id: str) -> dict[str, Any]:
        meta_path = self.dataset_dir(dataset_id) / "metadata.json"
        if not meta_path.is_file():
            raise HTTPException(status_code=404, detail=f"Metadata missing for '{dataset_id}'.")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def list_available_models(self) -> list[str]:
        if not self.models_root.is_dir():
            return []
        found: list[str] = []
        for manifest in sorted(self.models_root.glob("*/*/run_manifest.json")):
            rel = manifest.parent.relative_to(self.models_root)
            found.append(str(rel))
        return found

    def _dataset_config_path(self, dataset_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "mapping_config.json"

    def _save_dataset_config(
        self,
        dataset_id: str,
        *,
        adapter_name: str | None,
        mapping_config: dict[str, Any] | None,
        model_run_path: str | None = None,
        update_model_run_path: bool = True,
    ) -> None:
        path = self._dataset_config_path(dataset_id)
        existing = self._load_dataset_config(dataset_id) or {}
        saved_model = (
            model_run_path if update_model_run_path else existing.get("model_run_path")
        )
        payload: dict[str, Any] = {
            "mode": "mapping" if mapping_config is not None else "adapter",
            "adapter_name": None if mapping_config is not None else adapter_name,
            "mapping_config": mapping_config,
            "model_run_path": saved_model,
            "updated_at_utc": _utc_now(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_dataset_config(self, dataset_id: str) -> dict[str, Any] | None:
        path = self._dataset_config_path(dataset_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        # Never surface non-boolean confirmed values as confirmed.
        mc = data.get("mapping_config")
        if isinstance(mc, dict) and mc.get("confirmed") is not True:
            mc["confirmed"] = False
        return data

    def get_dataset_detail(
        self, dataset_id: str, username: str, role: str
    ) -> dict[str, Any]:
        meta = dict(self.assert_dataset_access(dataset_id, username, role))
        ds_dir = self.dataset_dir(dataset_id)
        insp = meta.get("inspection_report") or {}
        if not insp.get("suggested_mapping_config"):
            try:
                raw_path = self._raw_path_for(dataset_id)
                sample_df = load_tabular_file(raw_path, nrows=5000)
                insp = inspect_dataset_schema(
                    sample_df, dataset_name=meta.get("original_filename")
                ).to_dict()
                meta["inspection_report"] = insp
            except Exception:
                pass
        meta["has_validation"] = (ds_dir / "validation_report.json").is_file()
        meta["has_analysis"] = (ds_dir / "analysis_summary.json").is_file()
        meta["saved_config"] = self._load_dataset_config(dataset_id)
        meta["model_registry"] = self._load_model_registry(dataset_id)
        meta["is_paysim_compatible"] = _is_paysim_columns(insp)
        suggested_cfg = insp.get("suggested_mapping_config")
        if isinstance(suggested_cfg, dict):
            suggested_cfg = {**suggested_cfg, "confirmed": False}
        meta["suggested_mapping_config"] = suggested_cfg
        meta["missing_required_fields"] = insp.get("missing_required_fields") or []
        val_adapter = None
        val_path = ds_dir / "validation_report.json"
        if val_path.is_file():
            try:
                vr = json.loads(val_path.read_text(encoding="utf-8"))
                val_adapter = (
                    (vr.get("capabilities") or {}).get("adapter_name")
                    or (vr.get("validation_report") or {}).get("adapter_name")
                )
            except json.JSONDecodeError:
                val_adapter = None
        meta["validation_adapter_name"] = val_adapter
        return meta

    def assert_dataset_access(
        self, dataset_id: str, username: str, role: str
    ) -> dict[str, Any]:
        meta = self.load_metadata(dataset_id)
        if role == "admin":
            return meta
        owner = meta.get("owner_username")
        if owner != username:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this dataset.",
            )
        return meta

    def delete_dataset(self, dataset_id: str, username: str, role: str) -> dict[str, Any]:
        meta = self.assert_dataset_access(dataset_id, username, role)
        if meta.get("is_demo_dataset") or meta.get("protected"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Demo dataset is protected and cannot be deleted.",
            )
        ds_dir = self.dataset_dir(dataset_id)
        self._cleanup_dir(ds_dir)
        with self._lock:
            self._graph_cache.pop(dataset_id, None)
        return {"deleted": True, "dataset_id": dataset_id}

    def list_datasets(
        self, *, username: str | None = None, role: str = "admin"
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for d in sorted(self.datasets_dir.iterdir()):
            if not d.is_dir():
                continue
            meta_file = d / "metadata.json"
            if not meta_file.is_file():
                continue
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if role != "admin" and username is not None and meta.get("owner_username") != username:
                continue
            analysis_file = d / "analysis_summary.json"
            analysis_name = None
            rec_mode = None
            if analysis_file.is_file():
                a = json.loads(analysis_file.read_text(encoding="utf-8"))
                analysis_name = a.get("dataset_name")
                rec_mode = a.get("recommended_mode")
            items.append(
                {
                    "dataset_id": meta["dataset_id"],
                    "original_filename": meta["original_filename"],
                    "stored_format": meta["stored_format"],
                    "size_bytes": meta["size_bytes"],
                    "created_at_utc": meta["created_at_utc"],
                    "has_validation": (d / "validation_report.json").is_file(),
                    "has_analysis": analysis_file.is_file(),
                    "analysis_dataset_name": analysis_name,
                    "recommended_mode": rec_mode,
                }
            )
        return items

    async def save_uploaded_dataset(
        self, upload: UploadFile, *, owner_username: str | None = None
    ) -> dict[str, Any]:
        raw_name = upload.filename or "upload.csv"
        safe_filename = Path(raw_name).name  # Strip any directory traversal segments.
        suffix = Path(safe_filename).suffix.lower()
        if suffix not in SUPPORTED_TABULAR_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_TABULAR_EXTENSIONS))
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type '{suffix}'. Allowed: {supported}",
            )

        dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
        target_dir = self.datasets_dir / dataset_id
        target_dir.mkdir(parents=True, exist_ok=False)
        raw_path = target_dir / f"raw{suffix}"

        total_bytes = 0
        try:
            with raw_path.open("wb") as handle:
                while True:
                    chunk = await upload.read(_UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > self.settings.max_upload_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail=(
                                f"Uploaded file exceeds max_upload_bytes limit "
                                f"({self.settings.max_upload_bytes} bytes)."
                            ),
                        )
                    handle.write(chunk)

            if total_bytes == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded file is empty.",
                )

            # Inspect schema (bounded read for fast upload responsiveness).
            sample_df = load_tabular_file(raw_path, nrows=5000)
            inspection = inspect_dataset_schema(
                sample_df, dataset_name=safe_filename
            ).to_dict()
            sha256 = compute_sha256(raw_path)
        except HTTPException:
            self._cleanup_dir(target_dir)
            raise
        except Exception as exc:
            self._cleanup_dir(target_dir)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to parse uploaded dataset: {exc}",
            ) from exc

        meta = {
            "dataset_id": dataset_id,
            "original_filename": safe_filename,
            "stored_filename": raw_path.name,
            "stored_format": suffix.lstrip("."),
            "size_bytes": total_bytes,
            "sha256": sha256,
            "owner_username": owner_username,
            "created_at_utc": _utc_now(),
            "inspection_report": inspection,
        }
        (target_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return meta

    def register_local_dataset(self, source_path: Path, display_name: str | None = None) -> dict[str, Any]:
        """Register an existing local file (e.g., PaySim CSV) via symlink/reference without copying."""
        resolved = source_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Local dataset not found: {resolved}")
        suffix = resolved.suffix.lower()
        if suffix not in SUPPORTED_TABULAR_EXTENSIONS:
            raise ValueError(f"Unsupported extension: {suffix}")

        dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
        target_dir = self.datasets_dir / dataset_id
        target_dir.mkdir(parents=True, exist_ok=False)
        sample_df = load_tabular_file(resolved, nrows=5000)
        inspection = inspect_dataset_schema(
            sample_df, dataset_name=display_name or resolved.name
        ).to_dict()
        meta = {
            "dataset_id": dataset_id,
            "original_filename": display_name or resolved.name,
            "external_source_path": str(resolved),
            "stored_format": suffix.lstrip("."),
            "size_bytes": int(resolved.stat().st_size),
            "sha256": compute_sha256(resolved),
            "created_at_utc": _utc_now(),
            "inspection_report": inspection,
        }
        (target_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return meta

    def _raw_path_for(self, dataset_id: str) -> Path:
        ds_dir = self.dataset_dir(dataset_id)
        meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))
        if "external_source_path" in meta:
            path = Path(meta["external_source_path"])
            if not path.is_file():
                raise HTTPException(status_code=404, detail="Referenced source dataset missing.")
            return path
        return ds_dir / meta["stored_filename"]

    def _model_registry_path(self, dataset_id: str) -> Path:
        return self.dataset_dir(dataset_id) / "model_registry.json"

    def _save_model_registry(self, dataset_id: str, payload: dict[str, Any]) -> None:
        self._model_registry_path(dataset_id).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def _load_model_registry(self, dataset_id: str) -> dict[str, Any] | None:
        path = self._model_registry_path(dataset_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        # Verify saved model bundle still exists on disk.
        rel = data.get("model_run_path")
        if data.get("status") == "active" and rel:
            try:
                mdir = resolve_contained_path(self.models_root, str(rel), "model_run_path")
                if not (mdir / "run_manifest.json").is_file():
                    data = {
                        **data,
                        "status": "unavailable",
                        "reason": "Registered model artifact is missing from disk.",
                    }
            except HTTPException:
                data = {**data, "status": "unavailable", "reason": "Invalid model path."}
        return data

    def validate_dataset(
        self,
        dataset_id: str,
        *,
        adapter_name: str | None = None,
        mapping_config: dict[str, Any] | None = None,
        nrows: int | None = None,
        auto_train: bool = False,
    ) -> dict[str, Any]:
        adapter = _resolve_adapter(adapter_name, mapping_config)
        raw_path = self._raw_path_for(dataset_id)
        limit = nrows or self.settings.default_analysis_max_rows
        raw_df = load_tabular_file(raw_path, nrows=limit)
        try:
            canonical_ds = adapter.adapt(raw_df, source_path=str(raw_path))
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        report = validate_canonical(canonical_ds).to_dict()
        payload: dict[str, Any] = {
            "dataset_id": dataset_id,
            "sampled_nrows": limit,
            "capabilities": canonical_ds.capabilities.to_dict(),
            "validation_report": report,
        }
        (self.dataset_dir(dataset_id) / "validation_report.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        if report.get("is_valid"):
            validated_cfg = (
                _build_mapping_config_from_dict(mapping_config).to_dict()
                if mapping_config is not None
                else None
            )
            self._save_dataset_config(
                dataset_id,
                adapter_name=adapter_name if validated_cfg is None else None,
                mapping_config=validated_cfg,
                update_model_run_path=False,
            )
            if auto_train:
                cleaned_ds, cleaning_summary = clean_canonical(canonical_ds)
                engineered_ds = engineer_canonical_features(cleaned_ds)
                ds_dir = self.dataset_dir(dataset_id)
                engineered_ds.df.to_parquet(ds_dir / "features.parquet", index=False)
                val_with_caps = {
                    "dataset_id": dataset_id,
                    "capabilities": engineered_ds.capabilities.to_dict(),
                    "validation_report": report,
                    "cleaning_summary": cleaning_summary.to_dict(),
                }
                (ds_dir / "validation_report.json").write_text(
                    json.dumps(val_with_caps, indent=2), encoding="utf-8"
                )
                try:
                    trained = self.train_dataset_model(dataset_id, mode="auto")
                    payload["trained_model"] = trained
                    self._save_dataset_config(
                        dataset_id,
                        adapter_name=adapter_name if validated_cfg is None else None,
                        mapping_config=validated_cfg,
                        model_run_path=trained["model_run_path"],
                        update_model_run_path=True,
                    )
                except HTTPException as exc:
                    payload["trained_model"] = None
                    payload["training_error"] = str(exc.detail)
                payload["model_registry"] = self._load_model_registry(dataset_id)
            payload["saved_config"] = self._load_dataset_config(dataset_id)
        return payload

    def predict_dataset(
        self,
        dataset_id: str,
        *,
        model_run_path: str,
        max_rows: int = 100,
        currency: str | None = None,
        amount_unit: str | None = None,
    ) -> dict[str, Any]:
        ds_dir = self.dataset_dir(dataset_id)
        features_path = ds_dir / "features.parquet"
        if not features_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Dataset has not been analyzed yet. Call POST /analyze first.",
            )

        model_dir = resolve_contained_path(self.models_root, model_run_path, "model_run_path")
        if not (model_dir / "run_manifest.json").is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model bundle not found under models/: {model_run_path}",
            )

        bundle = load_model_bundle(model_dir)
        df = pd.read_parquet(features_path).head(max_rows)
        predictor = FraudPredictor(bundle)
        try:
            records, warnings = predictor.predict(
                df, currency=currency, amount_unit=amount_unit
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return {
            "dataset_id": dataset_id,
            "model_run_path": model_run_path,
            "model_name": bundle.model_name,
            "mode": bundle.mode,
            "row_count": len(records),
            "warnings": warnings,
            "predictions": [r.to_dict() for r in records],
        }

    def train_dataset_model(
        self,
        dataset_id: str,
        *,
        mode: str = "auto",
        calibration_method: str = "none",
        max_train_rows: int | None = 50_000,
    ) -> dict[str, Any]:
        """Train a dataset-compatible ML bundle using Phase 3's canonical trainer."""
        ds_dir = self.dataset_dir(dataset_id)
        features_path = ds_dir / "features.parquet"
        val_path = ds_dir / "validation_report.json"

        # If validated/configured but features.parquet hasn't been materialized yet, build it now.
        if not features_path.is_file() or not val_path.is_file():
            saved = self._load_dataset_config(dataset_id)
            if not saved:
                raise HTTPException(
                    status_code=409,
                    detail="Validate or confirm mapping for this dataset before training a model.",
                )
            adapter = _resolve_adapter(saved.get("adapter_name"), saved.get("mapping_config"))
            raw_path = self._raw_path_for(dataset_id)
            raw_df = load_tabular_file(raw_path, nrows=self.settings.default_analysis_max_rows)
            canonical_ds = adapter.adapt(raw_df, source_path=str(raw_path))
            validation = validate_canonical(canonical_ds)
            cleaned_ds, cleaning_summary = clean_canonical(canonical_ds)
            engineered_ds = engineer_canonical_features(cleaned_ds)
            engineered_ds.df.to_parquet(features_path, index=False)
            val_payload = {
                "dataset_id": dataset_id,
                "capabilities": engineered_ds.capabilities.to_dict(),
                "validation_report": validation.to_dict(),
                "cleaning_summary": cleaning_summary.to_dict(),
            }
            val_path.write_text(json.dumps(val_payload, indent=2), encoding="utf-8")
        else:
            val_payload = json.loads(val_path.read_text(encoding="utf-8"))
            df_feat = pd.read_parquet(features_path)
            caps_obj = DatasetCapabilities(**val_payload["capabilities"])
            engineered_ds = CanonicalDataset(df=df_feat, capabilities=caps_obj)

        caps_dict = val_payload["capabilities"]
        row_count = int(caps_dict.get("row_count") or len(engineered_ds.df))
        if row_count < 10:
            reason = (
                f"Dataset has only {row_count} row(s); at least 10 rows with usable numeric "
                "transaction amounts are required to train a fraud or anomaly model."
            )
            self._save_model_registry(
                dataset_id,
                {
                    "dataset_id": dataset_id,
                    "dataset_name": caps_dict["dataset_name"],
                    "status": "unsuitable",
                    "training_mode": "unavailable",
                    "model_run_path": None,
                    "model_name": None,
                    "feature_count": 0,
                    "trained_at_utc": _utc_now(),
                    "test_metrics": {},
                    "warnings": [reason],
                    "reason": reason,
                },
            )
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=reason)

        pred_cols = get_canonical_predictive_columns(engineered_ds)
        manifest = {
            "pipeline_mode": "canonical",
            "dataset_name": caps_dict["dataset_name"],
            "capabilities": caps_dict,
            "predictive_feature_columns": pred_cols,
            "artifacts": {"features_parquet": str(features_path.resolve())},
        }
        manifest_path = ds_dir / "ml_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        run_id = f"{dataset_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        extra_warnings: list[str] = []
        try:
            train_res = run_training(
                manifest_path,
                output_root=self.models_root,
                mode=mode,  # type: ignore[arg-type]
                calibration_method=calibration_method,  # type: ignore[arg-type]
                max_train_rows=max_train_rows,
                rf_n_estimators=40,
                rf_max_depth=10,
                run_id=run_id,
            )
        except ValueError as exc:
            # In auto mode, gracefully fall back to unsupervised anomaly detection if
            # supervised training cannot proceed (e.g. too few positive class examples in splits).
            if mode == "auto" and caps_dict.get("can_run_unlabeled_anomaly_detection"):
                extra_warnings.append(
                    f"Supervised training skipped ({exc}); trained unsupervised anomaly detection instead."
                )
                try:
                    train_res = run_training(
                        manifest_path,
                        output_root=self.models_root,
                        mode="unsupervised",
                        calibration_method="none",
                        max_train_rows=max_train_rows,
                        run_id=f"{run_id}_unsup",
                    )
                except ValueError as unsup_exc:
                    reason = str(unsup_exc)
                    self._save_model_registry(
                        dataset_id,
                        {
                            "dataset_id": dataset_id,
                            "dataset_name": caps_dict["dataset_name"],
                            "status": "unsuitable",
                            "training_mode": "unavailable",
                            "model_run_path": None,
                            "model_name": None,
                            "feature_count": 0,
                            "trained_at_utc": _utc_now(),
                            "test_metrics": {},
                            "warnings": [reason],
                            "reason": reason,
                        },
                    )
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST, detail=reason
                    ) from unsup_exc
            else:
                reason = str(exc)
                self._save_model_registry(
                    dataset_id,
                    {
                        "dataset_id": dataset_id,
                        "dataset_name": caps_dict["dataset_name"],
                        "status": "unsuitable",
                        "training_mode": "unavailable",
                        "model_run_path": None,
                        "model_name": None,
                        "feature_count": 0,
                        "trained_at_utc": _utc_now(),
                        "test_metrics": {},
                        "warnings": [reason],
                        "reason": reason,
                    },
                )
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=reason) from exc

        run_dir = Path(train_res["run_dir"]).resolve()
        rel_model_path = str(run_dir.relative_to(self.models_root.resolve()))
        eval_report = train_res.get("evaluation_report") or {}
        selected_metrics = eval_report.get("selected_model_metrics") or {}
        test_metrics = selected_metrics.get("test") or {}
        warnings = extra_warnings + list(eval_report.get("split_warnings") or [])
        if row_count < 500:
            warnings.append(
                f"Small dataset ({row_count} rows): evaluation metrics reflect a small split and should be interpreted cautiously."
            )

        trained_at = _utc_now()
        registry_entry = {
            "dataset_id": dataset_id,
            "dataset_name": caps_dict["dataset_name"],
            "status": "active",
            "training_mode": train_res["training_mode"],
            "model_run_path": rel_model_path,
            "model_name": train_res["selected_model_name"],
            "feature_count": int((train_res.get("run_manifest") or {}).get("feature_count") or len(pred_cols)),
            "trained_at_utc": trained_at,
            "test_metrics": test_metrics,
            "warnings": warnings,
            "reason": None,
        }
        self._save_model_registry(dataset_id, registry_entry)

        return {
            "dataset_id": dataset_id,
            "model_run_path": rel_model_path,
            "training_mode": train_res["training_mode"],
            "selected_model_name": train_res["selected_model_name"],
            "feature_count": registry_entry["feature_count"],
            "runtime_seconds": float(train_res["total_runtime_seconds"]),
            "test_metrics": test_metrics,
            "warnings": warnings,
        }

    # --- Job tracking & aligned background analysis ---

    def _job_path(self, job_id: str) -> Path:
        safe_id = validate_safe_id(job_id, "job_id")
        return self.jobs_dir / f"{safe_id}.json"

    def _write_job(self, job_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._job_path(job_id).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_job(self, job_id: str) -> dict[str, Any]:
        path = self._job_path(job_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        jobs.sort(key=lambda j: j.get("created_at_utc", ""), reverse=True)
        return jobs

    def create_analysis_job(
        self,
        dataset_id: str,
        *,
        adapter_name: str | None = None,
        mapping_config: dict[str, Any] | None = None,
        model_run_path: str | None = None,
        auto_train_if_missing: bool = False,
        nrows: int | None = None,
        max_investigation_rows: int = 50,
        max_graph_nodes: int = 25_000,
        max_graph_edges: int = 50_000,
        max_cycle_depth: int = 4,
        max_cycles_found: int = 50,
    ) -> dict[str, Any]:
        # Validate inputs eagerly so bad requests fail with 400 immediately.
        meta = self.load_metadata(dataset_id)
        adapter = _resolve_adapter(adapter_name, mapping_config)
        validated_mapping_dict: dict[str, Any] | None = None
        if mapping_config is not None:
            cfg = _build_mapping_config_from_dict(mapping_config)
            avail_cols = [
                str(c["name"])
                for c in (meta.get("inspection_report") or {}).get("columns", [])
                if isinstance(c, dict) and "name" in c
            ]
            if avail_cols:
                try:
                    cfg.validate(available_columns=avail_cols)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
                    ) from exc
            validated_mapping_dict = cfg.to_dict()
        model_dir: Path | None = None
        normalized_model_path = (model_run_path or "").strip() or None
        if normalized_model_path is not None:
            model_dir = resolve_contained_path(
                self.models_root, normalized_model_path, "model_run_path"
            )
            if not (model_dir / "run_manifest.json").is_file():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Model bundle not found under models/: {normalized_model_path}",
                )

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job_payload: dict[str, Any] = {
            "job_id": job_id,
            "dataset_id": dataset_id,
            "status": "queued",
            "created_at_utc": _utc_now(),
            "started_at_utc": None,
            "completed_at_utc": None,
            "runtime_seconds": None,
            "peak_rss_mb": None,
            "slice_row_count": None,
            "error": None,
            "warnings": [],
            "summary": None,
        }
        self._write_job(job_id, job_payload)

        # Store parameters in closure for background execution.
        job_params = {
            "adapter": adapter,
            "adapter_name": adapter_name if validated_mapping_dict is None else None,
            "mapping_config": validated_mapping_dict,
            "model_dir": model_dir,
            "model_run_path": normalized_model_path,
            "auto_train_if_missing": bool(auto_train_if_missing),
            "nrows": nrows or self.settings.default_analysis_max_rows,
            "max_investigation_rows": max_investigation_rows,
            "graph_config": GraphConfig(
                max_nodes=max_graph_nodes,
                max_edges=max_graph_edges,
                max_cycle_depth=max_cycle_depth,
                max_cycles_found=max_cycles_found,
            ),
        }
        return {"job": job_payload, "params": job_params}

    def execute_analysis_job(self, job_id: str, dataset_id: str, params: dict[str, Any]) -> None:
        """Run Phase 2 -> 4 -> 3 -> 5 strictly on the SAME dataset slice."""
        t0 = time.perf_counter()
        job = self.get_job(job_id)
        job["status"] = "running"
        job["started_at_utc"] = _utc_now()
        self._write_job(job_id, job)

        try:
            ds_dir = self.dataset_dir(dataset_id)
            raw_path = self._raw_path_for(dataset_id)
            warnings: list[str] = []

            # 1. Phase 2: Canonical adapt -> validate -> clean -> engineer features on ONE slice.
            raw_df = load_tabular_file(raw_path, nrows=params["nrows"])
            canonical_ds = params["adapter"].adapt(raw_df, source_path=str(raw_path))
            validation = validate_canonical(canonical_ds)
            if validation.is_valid:
                self._save_dataset_config(
                    dataset_id,
                    adapter_name=params.get("adapter_name"),
                    mapping_config=params.get("mapping_config"),
                    model_run_path=params.get("model_run_path"),
                    update_model_run_path=False,
                )
            cleaned_ds, cleaning_summary = clean_canonical(canonical_ds)
            engineered_ds = engineer_canonical_features(cleaned_ds)
            caps = engineered_ds.capabilities

            features_path = ds_dir / "features.parquet"
            engineered_ds.df.to_parquet(features_path, index=False)
            (ds_dir / "validation_report.json").write_text(
                json.dumps(
                    {
                        "dataset_id": dataset_id,
                        "capabilities": caps.to_dict(),
                        "validation_report": validation.to_dict(),
                        "cleaning_summary": cleaning_summary.to_dict(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # 2. Phase 4: Graph intelligence on the EXACT SAME cleaned slice!
            graph_available = False
            graph_unavailable_reason: str | None = None
            graph_summary_dict: dict[str, Any] | None = None
            graph_groups: list[dict[str, Any]] = []
            graph_indicators: list[dict[str, Any]] = []

            if caps.can_run_graph_analysis:
                try:
                    time_col = (
                        "timestamp"
                        if caps.has_timestamp
                        else ("time_step" if caps.has_time_step else None)
                    )
                    engine = GraphIntelligenceEngine(config=params["graph_config"])
                    graph_result, graph_obj = engine.analyze_dataframe(
                        engineered_ds.df,
                        dataset_name=caps.dataset_name,
                        time_col=time_col,
                        time_unit=caps.time_unit,
                        amount_unit=caps.amount_unit,
                        default_currency=caps.default_currency,
                    )
                    graph_available = True
                    graph_summary_dict = graph_result.summary_dict()
                    graph_groups = [g.to_dict() for g in graph_result.groups]
                    graph_indicators = [i.to_dict() for i in graph_result.indicators]
                    warnings.extend(graph_result.warnings)

                    graph_result.account_features.to_parquet(
                        ds_dir / "graph_account_features.parquet", index=False
                    )
                    (ds_dir / "graph_indicators.json").write_text(
                        json.dumps(graph_indicators, indent=2), encoding="utf-8"
                    )
                    (ds_dir / "graph_groups.json").write_text(
                        json.dumps(graph_groups, indent=2), encoding="utf-8"
                    )
                    with self._lock:
                        self._graph_cache[dataset_id] = graph_obj
                except GraphUnsupportedError as exc:
                    graph_unavailable_reason = str(exc)
                    warnings.append(f"Graph analysis skipped: {exc}")
            else:
                graph_unavailable_reason = (
                    f"Graph analysis unsupported for dataset '{caps.dataset_name}' "
                    f"(origin_coverage={caps.origin_account_coverage:.2%}, "
                    f"destination_coverage={caps.destination_account_coverage:.2%})."
                )
                warnings.append(graph_unavailable_reason)

            (ds_dir / "graph_summary.json").write_text(
                json.dumps(
                    {
                        "graph_available": graph_available,
                        "reason": graph_unavailable_reason,
                        "summary": graph_summary_dict,
                        "groups": graph_groups,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # 3. Phase 3 + 5: ML scoring, SHAP explainability, & composite risk on SAME slice.
            model_bundle = None
            ml_model_name: str | None = None
            ml_mode = "unavailable"
            resolved_model_path = params.get("model_run_path")
            if params["model_dir"] is not None:
                model_bundle = load_model_bundle(params["model_dir"])
                ml_model_name = model_bundle.model_name
                ml_mode = model_bundle.mode
            elif params.get("auto_train_if_missing"):
                reg = self._load_model_registry(dataset_id)
                if reg and reg.get("status") == "active" and reg.get("model_run_path"):
                    candidate_dir = resolve_contained_path(
                        self.models_root, str(reg["model_run_path"]), "model_run_path"
                    )
                    if (candidate_dir / "run_manifest.json").is_file():
                        model_bundle = load_model_bundle(candidate_dir)
                        ml_model_name = model_bundle.model_name
                        ml_mode = model_bundle.mode
                        resolved_model_path = str(reg["model_run_path"])
                if model_bundle is None:
                    try:
                        trained = self.train_dataset_model(dataset_id, mode="auto")
                        trained_dir = resolve_contained_path(
                            self.models_root, trained["model_run_path"], "model_run_path"
                        )
                        model_bundle = load_model_bundle(trained_dir)
                        ml_model_name = model_bundle.model_name
                        ml_mode = model_bundle.mode
                        resolved_model_path = trained["model_run_path"]
                        warnings.extend(trained.get("warnings") or [])
                    except HTTPException as exc:
                        warnings.append(
                            f"Automatic ML training unavailable: {exc.detail}"
                        )
            else:
                warnings.append(
                    "No model_run_path supplied; ML prediction and SHAP explanation skipped."
                )
            params["model_run_path"] = resolved_model_path

            # Select bounded investigation rows strictly from the SAME analyzed slice.
            max_inv = params["max_investigation_rows"]
            slice_df = engineered_ds.df
            if "fraud_label" in slice_df.columns and caps.has_fraud_label:
                pos = slice_df.loc[slice_df["fraud_label"] == 1]
                neg = slice_df.loc[slice_df["fraud_label"] == 0]
                n_pos = min(len(pos), max_inv // 2)
                n_neg = max(0, max_inv - n_pos)
                inv_df = pd.concat([pos.head(n_pos), neg.head(n_neg)], ignore_index=True)
            else:
                inv_df = slice_df.head(max_inv).copy()

            # Explicitly distinguish unavailable graph evidence (None) from checked-no-match ([]).
            graph_linker = GraphEvidenceLinker(
                graph_indicators if graph_available else None,
                unavailable_reason=graph_unavailable_reason,
            )
            investigator = TransactionInvestigator(
                model_bundle=model_bundle,
                graph_linker=graph_linker,
                background_df=slice_df.head(100),
            )
            inv_records, inv_warnings = investigator.investigate_frame(
                inv_df,
                top_k_features=5,
                currency=caps.default_currency,
                amount_unit=caps.amount_unit,
            )
            warnings.extend(inv_warnings)

            serialized_inv = [r.to_dict() for r in inv_records]
            (ds_dir / "investigations.json").write_text(
                json.dumps(serialized_inv, indent=2), encoding="utf-8"
            )

            risk_band_counts: dict[str, int] = {}
            ml_flagged_count = 0
            graph_flagged_count = 0
            for r in inv_records:
                risk_band_counts[r.risk_score.risk_band] = (
                    risk_band_counts.get(r.risk_score.risk_band, 0) + 1
                )
                if r.ml_prediction and r.ml_prediction.get("predicted_flag") == 1:
                    ml_flagged_count += 1
                if (
                    r.graph_evidence.available
                    and len(r.graph_evidence.indicators) > 0
                    and r.risk_score.risk_band in {"moderate", "elevated", "high"}
                ):
                    graph_flagged_count += 1

            slice_count = int(len(slice_df))
            investigated_count = int(len(inv_records))
            analysis_summary = {
                "dataset_id": dataset_id,
                "dataset_name": caps.dataset_name,
                "recommended_mode": caps.recommended_mode,
                "analysis_mode": _derive_analysis_mode(ml_model_name, graph_available),
                "slice_row_count": slice_count,
                "total_investigated_rows": investigated_count,
                "unscored_row_count": max(0, slice_count - investigated_count),
                "ml_available": bool(ml_model_name),
                "ml_mode": ml_mode,
                "ml_model_name": ml_model_name,
                "ml_flagged_count": ml_flagged_count,
                "graph_available": graph_available,
                "graph_flagged_count": graph_flagged_count,
                "graph_unavailable_reason": graph_unavailable_reason,
                "graph_indicator_counts": (
                    graph_summary_dict.get("indicator_counts", {})
                    if graph_summary_dict
                    else {}
                ),
                "graph_group_count": len(graph_groups),
                "risk_band_counts": risk_band_counts,
                "predictive_feature_count": len(get_canonical_predictive_columns(engineered_ds)),
                "warnings": warnings,
                "score_disclaimer": (
                    "combined_risk_score (0-100) is an uncalibrated composite triage indicator. "
                    "It is NOT a fraud probability. Missing graph evidence is explicitly marked "
                    "unavailable and never silently treated as zero risk."
                ),
            }
            (ds_dir / "analysis_summary.json").write_text(
                json.dumps(analysis_summary, indent=2), encoding="utf-8"
            )
            self._save_dataset_config(
                dataset_id,
                adapter_name=params.get("adapter_name"),
                mapping_config=params.get("mapping_config"),
                model_run_path=params.get("model_run_path"),
                update_model_run_path=True,
            )

            job["status"] = "completed"
            job["completed_at_utc"] = _utc_now()
            job["runtime_seconds"] = round(time.perf_counter() - t0, 3)
            job["peak_rss_mb"] = _peak_rss_mb()
            job["slice_row_count"] = int(len(slice_df))
            job["warnings"] = warnings
            job["summary"] = analysis_summary
            self._write_job(job_id, job)
        except Exception as exc:
            job["status"] = "failed"
            job["completed_at_utc"] = _utc_now()
            job["runtime_seconds"] = round(time.perf_counter() - t0, 3)
            job["peak_rss_mb"] = _peak_rss_mb()
            job["error"] = str(exc)
            self._write_job(job_id, job)

    def get_graph_summary(self, dataset_id: str) -> dict[str, Any]:
        ds_dir = self.dataset_dir(dataset_id)
        path = ds_dir / "graph_summary.json"
        if not path.is_file():
            raise HTTPException(
                status_code=409,
                detail="Dataset has not been analyzed yet. Call POST /analyze first.",
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"dataset_id": dataset_id, **data}

    def investigate_account(
        self,
        dataset_id: str,
        account_id: str,
        *,
        max_hops: int = 2,
        max_nodes: int = 50,
    ) -> dict[str, Any]:
        ds_dir = self.dataset_dir(dataset_id)
        summary = self.get_graph_summary(dataset_id)
        if not summary["graph_available"]:
            raise HTTPException(
                status_code=409,
                detail=summary.get("reason") or "Graph analysis unsupported for this dataset.",
            )

        acct_path = ds_dir / "graph_account_features.parquet"
        acct_features: dict[str, Any] | None = None
        if acct_path.is_file():
            af = pd.read_parquet(acct_path)
            matched = af.loc[af["account_id"] == account_id]
            if not matched.empty:
                acct_features = matched.iloc[0].to_dict()

        ind_path = ds_dir / "graph_indicators.json"
        indicators: list[dict[str, Any]] = []
        if ind_path.is_file():
            all_inds = json.loads(ind_path.read_text(encoding="utf-8"))
            indicators = [i for i in all_inds if str(i.get("account_id")) == account_id]

        nb_dict: dict[str, Any] | None = None
        with self._lock:
            graph_obj = self._graph_cache.get(dataset_id)
        if graph_obj is None:
            graph_obj = self._rebuild_graph_from_disk(ds_dir)
        if graph_obj is not None:
            nb_dict = graph_obj.extract_neighborhood(
                account_id, max_hops=max_hops, max_nodes=max_nodes
            ).to_dict()

        if acct_features is None and not indicators and nb_dict is None:
            raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found.")

        return {
            "dataset_id": dataset_id,
            "account_id": account_id,
            "graph_available": True,
            "account_features": acct_features,
            "indicators": indicators,
            "neighborhood": nb_dict,
        }

    def get_graph_network(
        self,
        dataset_id: str,
        *,
        max_nodes: int = 120,
        max_edges: int = 300,
    ) -> dict[str, Any]:
        """Return a bounded, evidence-backed network snapshot strictly for ``dataset_id``."""
        ds_dir = self.dataset_dir(dataset_id)
        summary = self.get_graph_summary(dataset_id)
        if not summary.get("graph_available"):
            return {
                "dataset_id": dataset_id,
                "graph_available": False,
                "reason": summary.get("reason")
                or "Graph analysis unsupported for this dataset.",
            }

        stats = summary.get("summary") or {}
        groups_raw = summary.get("groups") or []
        val_meta: dict[str, Any] = {}
        val_path = ds_dir / "validation_report.json"
        if val_path.is_file():
            try:
                val_meta = json.loads(val_path.read_text(encoding="utf-8")).get(
                    "capabilities", {}
                )
            except json.JSONDecodeError:
                val_meta = {}

        # Load real account-level graph features.
        acct_features_map: dict[str, dict[str, Any]] = {}
        acct_path = ds_dir / "graph_account_features.parquet"
        if acct_path.is_file():
            af = pd.read_parquet(acct_path)
            for row in af.to_dict(orient="records"):
                aid = str(row.get("account_id", "")).strip()
                if aid:
                    clean_row = {
                        k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                        for k, v in row.items()
                    }
                    acct_features_map[aid] = clean_row

        # Load real graph indicators.
        all_indicators: list[dict[str, Any]] = []
        ind_path = ds_dir / "graph_indicators.json"
        if ind_path.is_file():
            try:
                all_indicators = json.loads(ind_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                all_indicators = []

        # Load real investigation risk scores strictly for this dataset.
        inv_by_tx: dict[str, dict[str, Any]] = {}
        inv_by_acct: dict[str, list[dict[str, Any]]] = {}
        inv_path = ds_dir / "investigations.json"
        if inv_path.is_file():
            try:
                inv_items = json.loads(inv_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                inv_items = []
            for item in inv_items:
                tx_ref = str(item.get("transaction_ref") or "").strip()
                if tx_ref:
                    inv_by_tx[tx_ref] = item
                for acct_key in ("origin_account_id", "destination_account_id"):
                    aid = item.get(acct_key)
                    if aid:
                        inv_by_acct.setdefault(str(aid).strip(), []).append(item)

        # Index indicators by explicit account_id AND by transaction_refs they cite.
        ind_by_acct: dict[str, list[dict[str, Any]]] = {}
        ind_tx_refs: set[str] = set()
        for ind in all_indicators:
            aid = str(ind.get("account_id") or "").strip()
            if aid:
                ind_by_acct.setdefault(aid, []).append(ind)
            for ref in ind.get("transaction_refs") or []:
                ref_s = str(ref).strip()
                if ref_s:
                    ind_tx_refs.add(ref_s)

        # Load bounded real transaction rows from features.parquet (no fraud_label!).
        features_path = ds_dir / "features.parquet"
        if not features_path.is_file():
            return {
                "dataset_id": dataset_id,
                "graph_available": False,
                "reason": "Engineered features artifact is missing for this dataset.",
            }

        df = pd.read_parquet(features_path)
        time_col = (
            "timestamp"
            if "timestamp" in df.columns and df["timestamp"].notna().any()
            else ("time_step" if "time_step" in df.columns and df["time_step"].notna().any() else None)
        )
        valid_df, _, _, _ = prepare_valid_edges(
            df, min_graph_id_coverage=0.0, time_col=time_col
        )

        # Attach tx_ref lookups for indicators referencing specific transactions.
        tx_ind_map: dict[str, list[dict[str, Any]]] = {}
        for ind in all_indicators:
            for ref in ind.get("transaction_refs") or []:
                ref_s = str(ref).strip()
                if ref_s:
                    tx_ind_map.setdefault(ref_s, []).append(ind)

        # Prioritize accounts with indicators or elevated/high risk, then volume/degree.
        priority_scores: dict[str, tuple[int, float, float]] = {}
        all_accts = (
            set(valid_df["origin_account_id"].unique())
            | set(valid_df["destination_account_id"].unique())
        )
        band_rank = {"high": 4, "elevated": 3, "moderate": 2, "low": 1}
        for aid in all_accts:
            af_row = acct_features_map.get(aid, {})
            max_band = max(
                (band_rank.get(str((i.get("risk_score") or {}).get("risk_band") or ""), 0) for i in inv_by_acct.get(aid, [])),
                default=0,
            )
            has_ind = 1 if aid in ind_by_acct else 0
            vol = float(af_row.get("total_volume") or af_row.get("abs_total_volume") or 0.0)
            deg = float(af_row.get("total_degree") or 0.0)
            priority_scores[aid] = (max(max_band, 2 if has_ind else 0), vol, deg)

        ordered_accts = sorted(
            all_accts, key=lambda a: priority_scores.get(a, (0, 0.0, 0.0)), reverse=True
        )
        truncated = len(ordered_accts) > max_nodes
        if truncated:
            # On large sparse graphs, expand 1-hop neighbors around top priority seeds
            # so real money-movement relationships stay connected instead of isolated dots.
            adj_full: dict[str, set[str]] = {}
            for src_v, dst_v in zip(
                valid_df["origin_account_id"].tolist(),
                valid_df["destination_account_id"].tolist(),
            ):
                adj_full.setdefault(src_v, set()).add(dst_v)
                adj_full.setdefault(dst_v, set()).add(src_v)
            selected_accts: set[str] = set()
            for seed in ordered_accts:
                if len(selected_accts) >= max_nodes:
                    break
                selected_accts.add(seed)
                for nb in sorted(
                    adj_full.get(seed, ()),
                    key=lambda a: priority_scores.get(a, (0, 0.0, 0.0)),
                    reverse=True,
                )[:6]:
                    if len(selected_accts) >= max_nodes:
                        break
                    selected_accts.add(nb)
        else:
            selected_accts = set(ordered_accts)

        sub_df = valid_df.loc[
            valid_df["origin_account_id"].isin(selected_accts)
            & valid_df["destination_account_id"].isin(selected_accts)
        ].copy()

        # Build edge aggregates strictly from real transactions between selected accounts.
        edge_df = aggregate_directed_edges(
            sub_df, time_col=time_col, sample_refs_per_edge=5
        )
        if len(edge_df) > max_edges:
            truncated = True
            edge_df = edge_df.sort_values(
                ["tx_count", "abs_total_amount"], ascending=[False, False], kind="mergesort"
            ).head(max_edges)

        # Map sampled transaction rows for instant edge & account detail inspection.
        has_type = "transaction_type" in sub_df.columns
        has_ccy = "currency" in sub_df.columns
        tx_rows_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        tx_rows_by_acct: dict[str, list[dict[str, Any]]] = {}
        allowed_pairs = {
            (str(r.origin_account_id), str(r.destination_account_id))
            for r in edge_df.itertuples(index=False)
        }
        available_types: set[str] = set()
        for row in sub_df.to_dict(orient="records"):
            src = str(row["origin_account_id"])
            dst = str(row["destination_account_id"])
            if (src, dst) not in allowed_pairs:
                continue
            tx_ref = str(row["_tx_ref"])
            inv = inv_by_tx.get(tx_ref)
            rs = (inv or {}).get("risk_score") or {}
            ml = (inv or {}).get("ml_prediction") or {}
            t_type = None
            if has_type:
                val = row.get("transaction_type")
                if val is not None and not pd.isna(val):
                    t_type = str(val)
                    available_types.add(t_type)
            t_val = None
            if time_col is not None:
                raw_t = row.get(time_col)
                if raw_t is not None and not pd.isna(raw_t):
                    t_val = str(raw_t)
            ccy_val = None
            if has_ccy:
                raw_c = row.get("currency")
                if raw_c is not None and not pd.isna(raw_c):
                    ccy_val = str(raw_c)
            else:
                ccy_val = val_meta.get("default_currency")

            tx_obj: dict[str, Any] = {
                "transaction_ref": tx_ref,
                "origin_account_id": src,
                "destination_account_id": dst,
                "amount": float(row["amount"]),
                "currency": ccy_val,
                "timestamp": t_val,
                "transaction_type": t_type,
                "investigated": inv is not None,
                "risk_score": rs.get("combined_risk_score") if rs.get("available") else None,
                "risk_band": rs.get("risk_band") if rs.get("available") else None,
                "ml_predicted_flag": ml.get("predicted_flag") if ml else None,
                "ml_mode": ml.get("mode") if ml else None,
                "indicator_linked": tx_ref in ind_tx_refs,
            }
            pair_list = tx_rows_by_pair.setdefault((src, dst), [])
            if len(pair_list) < 5:
                pair_list.append(tx_obj)
            for aid in (src, dst):
                acct_list = tx_rows_by_acct.setdefault(aid, [])
                if len(acct_list) < 8:
                    acct_list.append(tx_obj)

        # Build connected components inside the returned subgraph for truthful cluster IDs.
        adj: dict[str, set[str]] = {aid: set() for aid in selected_accts}
        for src, dst in allowed_pairs:
            adj.setdefault(src, set()).add(dst)
            adj.setdefault(dst, set()).add(src)
        acct_to_group: dict[str, str] = {}
        group_summaries: list[dict[str, Any]] = []
        visited_g: set[str] = set()
        g_idx = 1
        for aid in sorted(adj.keys()):
            if aid in visited_g:
                continue
            comp: list[str] = []
            stack = [aid]
            visited_g.add(aid)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj.get(cur, ()):
                    if nb not in visited_g:
                        visited_g.add(nb)
                        stack.append(nb)
            gid = f"group_{g_idx:03d}"
            g_idx += 1
            for member in comp:
                acct_to_group[member] = gid
            comp_set = set(comp)
            g_edges = [e for e in allowed_pairs if e[0] in comp_set and e[1] in comp_set]
            g_vol = float(
                sub_df.loc[
                    sub_df["origin_account_id"].isin(comp_set)
                    & sub_df["destination_account_id"].isin(comp_set),
                    "abs_amount",
                ].sum()
            )
            group_summaries.append(
                {
                    "group_id": gid,
                    "node_count": len(comp),
                    "edge_count": len(g_edges),
                    "total_volume": round(g_vol, 2),
                    "sample_accounts": sorted(comp)[:5],
                }
            )
        group_summaries.sort(key=lambda g: (g["node_count"], g["total_volume"]), reverse=True)

        # Build edges list.
        edges_out: list[dict[str, Any]] = []
        min_amt = float("inf")
        max_amt = 0.0
        for row in edge_df.itertuples(index=False):
            src = str(row.origin_account_id)
            dst = str(row.destination_account_id)
            abs_amt = float(row.abs_total_amount)
            min_amt = min(min_amt, abs_amt)
            max_amt = max(max_amt, abs_amt)
            sample_txs = tx_rows_by_pair.get((src, dst), [])
            risk_vals = [
                float(t["risk_score"]) for t in sample_txs if t["risk_score"] is not None
            ]
            max_risk = round(max(risk_vals), 2) if risk_vals else None
            edge_band = "unscored"
            if max_risk is not None:
                edge_band = (
                    "high"
                    if max_risk >= 75.0
                    else "elevated"
                    if max_risk >= 50.0
                    else "moderate"
                    if max_risk >= 25.0
                    else "low"
                )
            has_tx_ind = any(t["indicator_linked"] for t in sample_txs)
            has_acct_ind = (src in ind_by_acct) or (dst in ind_by_acct)
            has_flag = any(t["ml_predicted_flag"] == 1 for t in sample_txs)
            is_suspicious = bool(
                has_tx_ind
                or has_flag
                or edge_band in {"moderate", "elevated", "high"}
                or (has_acct_ind and edge_band != "low")
            )
            t_types = (
                list(row.transaction_types)
                if hasattr(row, "transaction_types") and isinstance(row.transaction_types, list)
                else []
            )
            edges_out.append(
                {
                    "id": f"{src}__{dst}",
                    "origin_account_id": src,
                    "destination_account_id": dst,
                    "tx_count": int(row.tx_count),
                    "total_amount": round(float(row.total_amount), 2),
                    "abs_total_amount": round(abs_amt, 2),
                    "transaction_types": t_types,
                    "min_time": None
                    if not hasattr(row, "min_time") or pd.isna(row.min_time)
                    else str(row.min_time),
                    "max_time": None
                    if not hasattr(row, "max_time") or pd.isna(row.max_time)
                    else str(row.max_time),
                    "sample_tx_refs": list(row.sample_tx_refs)
                    if isinstance(row.sample_tx_refs, list)
                    else [],
                    "sample_transactions": sample_txs,
                    "is_suspicious": is_suspicious,
                    "max_risk_score": max_risk,
                    "risk_band": edge_band,
                    "group_id": acct_to_group.get(src),
                }
            )

        # Build nodes list strictly from real account stats + indicators + investigations.
        in_tx_sub: dict[str, int] = {}
        out_tx_sub: dict[str, int] = {}
        in_amt_sub: dict[str, float] = {}
        out_amt_sub: dict[str, float] = {}
        for e in edges_out:
            src = e["origin_account_id"]
            dst = e["destination_account_id"]
            out_tx_sub[src] = out_tx_sub.get(src, 0) + e["tx_count"]
            in_tx_sub[dst] = in_tx_sub.get(dst, 0) + e["tx_count"]
            out_amt_sub[src] = out_amt_sub.get(src, 0.0) + e["abs_total_amount"]
            in_amt_sub[dst] = in_amt_sub.get(dst, 0.0) + e["abs_total_amount"]

        # Threshold for visual "high connectivity" highlight (top 15% degree, min 3).
        degrees = [
            int(acct_features_map.get(aid, {}).get("total_degree") or len(adj.get(aid, ())))
            for aid in selected_accts
        ]
        deg_thresh = 3
        if degrees:
            sorted_d = sorted(degrees)
            deg_thresh = max(3, sorted_d[int(0.85 * (len(sorted_d) - 1))])

        nodes_out: list[dict[str, Any]] = []
        for aid in sorted(selected_accts):
            af_row = acct_features_map.get(aid, {})
            direct_inds = list(ind_by_acct.get(aid, []))
            in_tx = int(af_row.get("in_tx_count") if af_row.get("in_tx_count") is not None else af_row.get("in_degree") if af_row.get("in_degree") is not None else in_tx_sub.get(aid, 0))
            out_tx = int(af_row.get("out_tx_count") if af_row.get("out_tx_count") is not None else af_row.get("out_degree") if af_row.get("out_degree") is not None else out_tx_sub.get(aid, 0))
            in_deg = int(af_row.get("in_degree") if af_row.get("in_degree") is not None else in_tx_sub.get(aid, 0))
            out_deg = int(af_row.get("out_degree") if af_row.get("out_degree") is not None else out_tx_sub.get(aid, 0))
            total_deg = int(af_row.get("total_degree") if af_row.get("total_degree") is not None else in_deg + out_deg)
            in_amt = float(af_row.get("incoming_total_amount") if af_row.get("incoming_total_amount") is not None else in_amt_sub.get(aid, 0.0))
            out_amt = float(af_row.get("outgoing_total_amount") if af_row.get("outgoing_total_amount") is not None else out_amt_sub.get(aid, 0.0))
            total_vol = float(af_row.get("total_volume") if af_row.get("total_volume") is not None else in_amt + out_amt)
            unique_cp = int(af_row.get("unique_counterparties") if af_row.get("unique_counterparties") is not None else len(adj.get(aid, ())))
            tx_freq = af_row.get("tx_frequency")

            acct_invs = inv_by_acct.get(aid, [])
            inv_scores = [
                float((i.get("risk_score") or {}).get("combined_risk_score"))
                for i in acct_invs
                if (i.get("risk_score") or {}).get("available")
                and (i.get("risk_score") or {}).get("combined_risk_score") is not None
            ]
            max_risk = round(max(inv_scores), 2) if inv_scores else None
            if max_risk is not None:
                risk_band = (
                    "high"
                    if max_risk >= 75.0
                    else "elevated"
                    if max_risk >= 50.0
                    else "moderate"
                    if max_risk >= 25.0
                    else "low"
                )
            else:
                risk_band = "unscored"

            has_high_conn_ind = any(
                i.get("indicator_name") == "high_counterparty_connectivity"
                for i in direct_inds
            )
            nodes_out.append(
                {
                    "account_id": aid,
                    "group_id": acct_to_group.get(aid),
                    "in_degree": in_deg,
                    "out_degree": out_deg,
                    "total_degree": total_deg,
                    "in_tx_count": in_tx,
                    "out_tx_count": out_tx,
                    "total_tx_count": in_tx + out_tx,
                    "incoming_total_amount": round(in_amt, 2),
                    "outgoing_total_amount": round(out_amt, 2),
                    "total_volume": round(total_vol, 2),
                    "unique_counterparties": unique_cp,
                    "tx_frequency": round(float(tx_freq), 4) if tx_freq is not None else None,
                    "risk_score": max_risk,
                    "risk_band": risk_band,
                    "indicators": direct_inds,
                    "indicator_count": len(direct_inds),
                    "has_suspicious_indicator": len(direct_inds) > 0,
                    "is_high_connectivity": bool(has_high_conn_ind or total_deg >= deg_thresh),
                    "recent_transactions": tx_rows_by_acct.get(aid, []),
                    "connected_accounts": sorted(adj.get(aid, ()))[:20],
                }
            )

        return {
            "dataset_id": dataset_id,
            "graph_available": True,
            "reason": None,
            "total_accounts_full": int(stats.get("unique_accounts_full") or len(all_accts)),
            "total_edges_full": int(stats.get("unique_directed_edges_full") or len(allowed_pairs)),
            "returned_node_count": len(nodes_out),
            "returned_edge_count": len(edges_out),
            "truncated": truncated,
            "default_currency": val_meta.get("default_currency"),
            "amount_unit": val_meta.get("amount_unit"),
            "available_transaction_types": sorted(available_types),
            "amount_range": {
                "min": 0.0 if min_amt == float("inf") else round(min_amt, 2),
                "max": round(max_amt, 2),
            },
            "groups": group_summaries or groups_raw,
            "nodes": nodes_out,
            "edges": edges_out,
        }

    def get_investigations(
        self,
        dataset_id: str,
        *,
        risk_band: str | None = None,
        min_score: float | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        ds_dir = self.dataset_dir(dataset_id)
        path = ds_dir / "investigations.json"
        if not path.is_file():
            raise HTTPException(
                status_code=409,
                detail="Dataset has not been analyzed yet. Call POST /analyze first.",
            )
        items = json.loads(path.read_text(encoding="utf-8"))
        if risk_band is not None:
            items = [i for i in items if i["risk_score"].get("risk_band") == risk_band]
        if min_score is not None:
            items = [
                i
                for i in items
                if (i["risk_score"].get("combined_risk_score") is not None)
                and i["risk_score"]["combined_risk_score"] >= min_score
            ]
        total = len(items)
        return {
            "dataset_id": dataset_id,
            "total": total,
            "offset": offset,
            "limit": limit,
            "items": items[offset : offset + limit],
        }

    def get_single_investigation(self, dataset_id: str, transaction_ref: str) -> dict[str, Any]:
        data = self.get_investigations(dataset_id, offset=0, limit=10_000)
        for item in data["items"]:
            if item.get("transaction_ref") == transaction_ref:
                return item
        raise HTTPException(
            status_code=404,
            detail=f"Transaction investigation '{transaction_ref}' not found.",
        )

    def get_dashboard_summary(self, dataset_id: str) -> dict[str, Any]:
        ds_dir = self.dataset_dir(dataset_id)
        path = ds_dir / "analysis_summary.json"
        if not path.is_file():
            raise HTTPException(
                status_code=409,
                detail="Dataset has not been analyzed yet. Call POST /analyze first.",
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=500,
                detail="Stored dashboard summary is corrupted.",
            ) from exc
        if not isinstance(data, dict):
            raise HTTPException(
                status_code=500,
                detail="Stored dashboard summary is invalid or null.",
            )
        if data.get("dataset_id") and data.get("dataset_id") != dataset_id:
            raise HTTPException(
                status_code=500,
                detail="Stored dashboard summary dataset_id does not match requested dataset.",
            )
        slice_count = int(data.get("slice_row_count") or 0)
        investigated_count = int(data.get("total_investigated_rows") or 0)
        data.setdefault(
            "analysis_mode",
            _derive_analysis_mode(data.get("ml_model_name"), bool(data.get("graph_available"))),
        )
        data.setdefault("unscored_row_count", max(0, slice_count - investigated_count))
        data.setdefault("ml_available", bool(data.get("ml_model_name")))
        if "ml_mode" not in data:
            inferred_ml_mode = "unavailable"
            if data.get("ml_model_name"):
                inv_file = ds_dir / "investigations.json"
                if inv_file.is_file():
                    try:
                        inv_rows = json.loads(inv_file.read_text(encoding="utf-8"))
                        for item in inv_rows:
                            mp = item.get("ml_prediction")
                            if isinstance(mp, dict) and mp.get("mode"):
                                inferred_ml_mode = str(mp["mode"])
                                break
                    except json.JSONDecodeError:
                        pass
                if inferred_ml_mode == "unavailable":
                    inferred_ml_mode = "supervised"
            data["ml_mode"] = inferred_ml_mode
        if "graph_flagged_count" not in data:
            gf = 0
            inv_file = ds_dir / "investigations.json"
            if inv_file.is_file():
                try:
                    inv_rows = json.loads(inv_file.read_text(encoding="utf-8"))
                    for item in inv_rows:
                        gv = item.get("graph_evidence") or {}
                        rs = item.get("risk_score") or {}
                        if (
                            gv.get("available")
                            and len(gv.get("indicators") or []) > 0
                            and rs.get("risk_band") in {"moderate", "elevated", "high"}
                        ):
                            gf += 1
                except json.JSONDecodeError:
                    pass
            data["graph_flagged_count"] = gf
        data.setdefault("model_registry", self._load_model_registry(dataset_id))
        return data

    def get_alerts(
        self,
        dataset_id: str,
        *,
        risk_band: str | None = None,
        min_score: float | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        data = self.get_investigations(
            dataset_id,
            risk_band=risk_band,
            min_score=min_score,
            offset=0,
            limit=10_000,
        )
        items = data["items"]
        items.sort(
            key=lambda i: (
                i["risk_score"]["combined_risk_score"]
                if i["risk_score"].get("combined_risk_score") is not None
                else -1.0
            ),
            reverse=True,
        )
        return {
            "dataset_id": dataset_id,
            "total": len(items),
            "offset": offset,
            "limit": limit,
            "items": items[offset : offset + limit],
        }

    def _rebuild_graph_from_disk(self, ds_dir: Path) -> DirectedTransactionGraph | None:
        features_path = ds_dir / "features.parquet"
        if not features_path.is_file():
            return None
        try:
            df = pd.read_parquet(features_path)
            time_col = (
                "timestamp"
                if "timestamp" in df.columns and df["timestamp"].notna().any()
                else ("time_step" if "time_step" in df.columns and df["time_step"].notna().any() else None)
            )
            valid_df, _, _, _ = prepare_valid_edges(df, min_graph_id_coverage=0.0, time_col=time_col)
            edge_df = aggregate_directed_edges(valid_df, time_col=time_col, sample_refs_per_edge=5)
            graph_obj = DirectedTransactionGraph.from_edge_aggregates(
                edge_df, GraphConfig(max_nodes=25_000, max_edges=50_000)
            )
            with self._lock:
                self._graph_cache[ds_dir.name] = graph_obj
            return graph_obj
        except Exception:
            return None

    @staticmethod
    def _cleanup_dir(path: Path) -> None:
        if path.is_dir():
            for child in path.rglob("*"):
                if child.is_file():
                    child.unlink(missing_ok=True)
            path.rmdir()

    def get_model_monitoring(self, dataset_id: str) -> dict[str, Any]:
        ds_dir = self.dataset_dir(dataset_id)
        try:
            dash = self.get_dashboard_summary(dataset_id)
        except HTTPException:
            dash = None
        return compute_model_monitoring(
            dataset_id=dataset_id,
            ds_dir=ds_dir,
            models_root=self.models_root,
            model_registry=self._load_model_registry(dataset_id),
            dashboard_summary=dash,
        )

    def get_account_timeline(
        self, dataset_id: str, account_id: str, *, limit: int = 100
    ) -> dict[str, Any]:
        ds_dir = self.dataset_dir(dataset_id)
        features_path = ds_dir / "features.parquet"
        if not features_path.is_file():
            raise HTTPException(
                status_code=409,
                detail="Dataset has not been analyzed yet. Call POST /analyze first.",
            )
        df = pd.read_parquet(features_path)
        if "origin_account_id" not in df.columns or "destination_account_id" not in df.columns:
            return {
                "dataset_id": dataset_id,
                "account_id": account_id,
                "available": False,
                "reason": "Account identifiers are not mapped for this dataset.",
                "events": [],
            }

        orig = df["origin_account_id"].astype("string").str.strip()
        dest = df["destination_account_id"].astype("string").str.strip()
        sub = df.loc[(orig == account_id) | (dest == account_id)].copy()
        if sub.empty:
            return {
                "dataset_id": dataset_id,
                "account_id": account_id,
                "available": True,
                "total_events": 0,
                "events": [],
            }

        time_col = (
            "timestamp"
            if "timestamp" in sub.columns and sub["timestamp"].notna().any()
            else ("time_step" if "time_step" in sub.columns and sub["time_step"].notna().any() else None)
        )
        if time_col:
            sub = sub.sort_values(time_col, ascending=True, kind="mergesort")

        # Load linked graph indicators and currency metadata
        ind_by_tx: dict[str, list[str]] = {}
        ind_path = ds_dir / "graph_indicators.json"
        if ind_path.is_file():
            try:
                for ind in json.loads(ind_path.read_text(encoding="utf-8")):
                    name = str(ind.get("indicator_name") or "")
                    for ref in ind.get("transaction_refs") or []:
                        ind_by_tx.setdefault(str(ref), []).append(name)
            except json.JSONDecodeError:
                pass

        default_ccy = None
        val_path = ds_dir / "validation_report.json"
        if val_path.is_file():
            try:
                default_ccy = json.loads(val_path.read_text(encoding="utf-8")).get("capabilities", {}).get("default_currency")
            except json.JSONDecodeError:
                pass

        events: list[dict[str, Any]] = []
        for row in sub.head(limit).to_dict(orient="records"):
            src = str(row.get("origin_account_id") or "")
            dst = str(row.get("destination_account_id") or "")
            direction = "outgoing" if src == account_id else "incoming"
            counterparty = dst if direction == "outgoing" else src
            tx_ref = (
                str(row["transaction_id"])
                if row.get("transaction_id") is not None and not pd.isna(row["transaction_id"])
                else f"row_{row.get('source_row_id', '')}"
            )
            t_val = row.get(time_col) if time_col else None
            events.append(
                {
                    "transaction_ref": tx_ref,
                    "timestamp": None if t_val is None or pd.isna(t_val) else str(t_val),
                    "direction": direction,
                    "counterparty_account_id": counterparty,
                    "amount": float(row.get("amount") or 0.0),
                    "currency": str(row["currency"]) if row.get("currency") is not None and not pd.isna(row["currency"]) else default_ccy,
                    "transaction_type": str(row["transaction_type"]) if row.get("transaction_type") is not None and not pd.isna(row["transaction_type"]) else None,
                    "indicators": sorted(set(ind_by_tx.get(tx_ref, []))),
                }
            )

        return {
            "dataset_id": dataset_id,
            "account_id": account_id,
            "available": True,
            "total_events": int(len(sub)),
            "events": events,
        }

