"""Protected background job status retrieval endpoints."""

from fastapi import APIRouter, Depends

from app.api.deps import get_current_user, get_workspace
from app.api.schemas import JobStatusResponse
from app.security.auth import AuthUser
from app.services.workspace_service import WorkspaceService

router = APIRouter()


@router.get("/jobs", response_model=list[JobStatusResponse], summary="List background analysis jobs")
def list_jobs(
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> list[JobStatusResponse]:
    allowed_ids = {
        d["dataset_id"] for d in workspace.list_datasets(username=user.username, role=user.role)
    }
    return [
        JobStatusResponse(**job)
        for job in workspace.list_jobs()
        if user.role == "admin" or job.get("dataset_id") in allowed_ids
    ]


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    summary="Retrieve status and summary for a background analysis job",
)
def get_job(
    job_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> JobStatusResponse:
    job = workspace.get_job(job_id)
    workspace.assert_dataset_access(job["dataset_id"], user.username, user.role)
    return JobStatusResponse(**job)
