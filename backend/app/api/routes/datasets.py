"""Protected dataset upload, inspection, validation, and background analysis endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile, status

from app.api.deps import get_current_user, get_workspace
from app.api.schemas import (
    DatasetAnalyzeRequest,
    DatasetSummaryResponse,
    DatasetUploadResponse,
    DatasetValidateRequest,
    JobAcceptedResponse,
)
from app.config.settings import Settings, get_settings
from app.security.auth import AuthUser
from app.services.workspace_service import WorkspaceService

router = APIRouter()


@router.post(
    "/datasets/upload",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and inspect a transaction dataset (isolated per upload & owner)",
)
async def upload_dataset(
    file: UploadFile = File(...),
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> DatasetUploadResponse:
    meta = await workspace.save_uploaded_dataset(file, owner_username=user.username)
    return DatasetUploadResponse(
        dataset_id=meta["dataset_id"],
        original_filename=meta["original_filename"],
        stored_format=meta["stored_format"],
        size_bytes=meta["size_bytes"],
        sha256=meta["sha256"],
        created_at_utc=meta["created_at_utc"],
        inspection_report=meta["inspection_report"],
    )


@router.get(
    "/datasets",
    response_model=list[DatasetSummaryResponse],
    summary="List isolated datasets accessible to the authenticated user",
)
def list_datasets(
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> list[DatasetSummaryResponse]:
    return [
        DatasetSummaryResponse(**item)
        for item in workspace.list_datasets(username=user.username, role=user.role)
    ]


@router.get(
    "/datasets/{dataset_id}",
    summary="Get dataset metadata, schema inspection report, and validation status",
)
def get_dataset(
    dataset_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    return workspace.get_dataset_detail(dataset_id, user.username, user.role)


@router.delete(
    "/datasets/{dataset_id}",
    summary="Delete an uploaded dataset owned by the user (demo datasets are protected)",
)
def delete_dataset(
    dataset_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    return workspace.delete_dataset(dataset_id, user.username, user.role)


@router.post(
    "/datasets/{dataset_id}/validate",
    summary="Validate a dataset using an explicit adapter or confirmed mapping config",
)
def validate_dataset(
    dataset_id: str,
    body: DatasetValidateRequest,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return workspace.validate_dataset(
        dataset_id,
        adapter_name=body.adapter_name,
        mapping_config=body.mapping_config,
        nrows=body.nrows,
        auto_train=body.auto_train,
    )


@router.post(
    "/datasets/{dataset_id}/analyze",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue aligned background analysis (Phase 2 -> 4 -> 3 -> 5 on same slice)",
)
def analyze_dataset(
    dataset_id: str,
    body: DatasetAnalyzeRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> JobAcceptedResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    created = workspace.create_analysis_job(
        dataset_id,
        adapter_name=body.adapter_name,
        mapping_config=body.mapping_config,
        model_run_path=body.model_run_path,
        auto_train_if_missing=body.auto_train_if_missing,
        nrows=body.nrows,
        max_investigation_rows=body.max_investigation_rows,
        max_graph_nodes=body.max_graph_nodes,
        max_graph_edges=body.max_graph_edges,
        max_cycle_depth=body.max_cycle_depth,
        max_cycles_found=body.max_cycles_found,
    )
    job = created["job"]
    background_tasks.add_task(
        workspace.execute_analysis_job,
        job["job_id"],
        dataset_id,
        created["params"],
    )
    return JobAcceptedResponse(
        job_id=job["job_id"],
        dataset_id=dataset_id,
        status=job["status"],
        status_url=f"{settings.api_v1_prefix}/jobs/{job['job_id']}",
    )
