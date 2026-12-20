"""Health-check and system-status endpoints."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.api.deps import get_current_user, get_workspace
from app.api.schemas import HealthResponse, SystemStatusResponse
from app.config.settings import Settings, get_settings
from app.data_processing.adapters.registry import list_registered_adapters
from app.security.auth import AuthUser
from app.services.workspace_service import WorkspaceService

router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="Check backend service health")
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return live backend service metadata without exposing secrets."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@router.get(
    "/status",
    response_model=SystemStatusResponse,
    summary="Check system readiness, adapters, datasets, models, and jobs",
)
def system_status(
    settings: Settings = Depends(get_settings),
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> SystemStatusResponse:
    jobs = workspace.list_jobs()
    active_jobs = sum(1 for j in jobs if j.get("status") in {"queued", "running"})
    return SystemStatusResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=datetime.now(timezone.utc).isoformat(),
        registered_adapters=list_registered_adapters(),
        dataset_count=len(workspace.list_datasets(username=user.username, role=user.role)),
        available_models=workspace.list_available_models(),
        active_jobs=active_jobs,
        total_jobs=len(jobs),
        max_upload_bytes=settings.max_upload_bytes,
    )
