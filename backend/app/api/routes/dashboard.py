"""Protected dashboard summary and prioritized alert retrieval endpoints."""

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_current_user, get_workspace
from app.api.schemas import DashboardSummaryResponse, PaginatedInvestigationsResponse
from app.security.auth import AuthUser
from app.services.workspace_service import WorkspaceService

router = APIRouter()


@router.get(
    "/datasets/{dataset_id}/dashboard/summary",
    response_model=DashboardSummaryResponse,
    summary="Retrieve aggregated dashboard KPIs and graph/ML availability status",
)
def dashboard_summary(
    dataset_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> DashboardSummaryResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return DashboardSummaryResponse(**workspace.get_dashboard_summary(dataset_id))


@router.get(
    "/datasets/{dataset_id}/alerts",
    response_model=PaginatedInvestigationsResponse,
    summary="Retrieve prioritized triage alerts sorted by composite heuristic score",
)
def list_alerts(
    dataset_id: str,
    risk_band: str | None = Query(default=None),
    min_score: float | None = Query(default=None, ge=0.0, le=100.0),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> PaginatedInvestigationsResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return PaginatedInvestigationsResponse(
        **workspace.get_alerts(
            dataset_id,
            risk_band=risk_band,
            min_score=min_score,
            offset=offset,
            limit=limit,
        )
    )
