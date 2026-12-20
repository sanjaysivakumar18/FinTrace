"""Protected transaction investigation endpoints with SHAP & risk breakdown."""

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_current_user, get_workspace
from app.api.schemas import PaginatedInvestigationsResponse
from app.security.auth import AuthUser
from app.services.workspace_service import WorkspaceService

router = APIRouter()


@router.get(
    "/datasets/{dataset_id}/investigations",
    response_model=PaginatedInvestigationsResponse,
    summary="List transaction investigations with SHAP explanations and risk breakdowns",
)
def list_investigations(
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
        **workspace.get_investigations(
            dataset_id,
            risk_band=risk_band,
            min_score=min_score,
            offset=offset,
            limit=limit,
        )
    )


@router.get(
    "/datasets/{dataset_id}/investigations/{transaction_ref}",
    summary="Get full SHAP + graph + risk breakdown for one transaction",
)
def get_investigation(
    dataset_id: str,
    transaction_ref: str,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return workspace.get_single_investigation(dataset_id, transaction_ref)
