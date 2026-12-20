"""Protected graph intelligence summary and account investigation endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_current_user, get_workspace
from app.api.schemas import (
    AccountInvestigationResponse,
    GraphNetworkResponse,
    GraphSummaryResponse,
)
from app.security.auth import AuthUser
from app.services.workspace_service import WorkspaceService

router = APIRouter()


@router.get(
    "/datasets/{dataset_id}/graph/network",
    response_model=GraphNetworkResponse,
    summary="Get bounded interactive account network with node risk and edge transaction details",
)
def graph_network(
    dataset_id: str,
    max_nodes: int = Query(default=120, ge=5, le=250),
    max_edges: int = Query(default=300, ge=5, le=600),
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> GraphNetworkResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return GraphNetworkResponse(
        **workspace.get_graph_network(
            dataset_id, max_nodes=max_nodes, max_edges=max_edges
        )
    )


@router.get(
    "/datasets/{dataset_id}/graph/summary",
    response_model=GraphSummaryResponse,
    summary="Get graph analysis summary, indicator counts, and connected groups",
)
def graph_summary(
    dataset_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> GraphSummaryResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return GraphSummaryResponse(**workspace.get_graph_summary(dataset_id))


@router.get(
    "/datasets/{dataset_id}/graph/accounts/{account_id}",
    response_model=AccountInvestigationResponse,
    summary="Investigate an account's graph features, indicators, and bounded neighborhood",
)
def investigate_account(
    dataset_id: str,
    account_id: str,
    max_hops: int = Query(default=2, ge=1, le=4),
    max_nodes: int = Query(default=50, ge=2, le=200),
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> AccountInvestigationResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return AccountInvestigationResponse(
        **workspace.investigate_account(
            dataset_id, account_id, max_hops=max_hops, max_nodes=max_nodes
        )
    )


@router.get(
    "/datasets/{dataset_id}/accounts/{account_id}/timeline",
    summary="Get chronological incoming and outgoing transactions for an account",
)
def account_timeline(
    dataset_id: str,
    account_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return workspace.get_account_timeline(dataset_id, account_id, limit=limit)
