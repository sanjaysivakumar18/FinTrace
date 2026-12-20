"""Protected investigation case management and PDF report export endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, Field

from app.api.deps import get_cases, get_current_user, get_workspace
from app.security.auth import AuthUser
from app.services.case_service import CaseService, CaseStatus
from app.services.pdf_report import build_investigation_pdf
from app.services.workspace_service import WorkspaceService

router = APIRouter()


class CaseCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    status: CaseStatus = "Open"
    transaction_refs: list[str] = Field(default_factory=list)
    account_ids: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    initial_note: str | None = Field(default=None, max_length=2000)


class CaseUpdateRequest(BaseModel):
    status: CaseStatus | None = None
    add_transaction_refs: list[str] = Field(default_factory=list)
    add_account_ids: list[str] = Field(default_factory=list)
    add_evidence_refs: list[str] = Field(default_factory=list)


class CaseNoteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


@router.get(
    "/datasets/{dataset_id}/cases",
    summary="List investigation cases for a dataset accessible to the current user",
)
def list_cases(
    dataset_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    cases: CaseService = Depends(get_cases),
    user: AuthUser = Depends(get_current_user),
) -> list[dict[str, Any]]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return cases.list_cases(dataset_id, username=user.username, role=user.role)


@router.post(
    "/datasets/{dataset_id}/cases",
    status_code=status.HTTP_201_CREATED,
    summary="Create a new investigation case linked to transactions and accounts",
)
def create_case(
    dataset_id: str,
    body: CaseCreateRequest,
    workspace: WorkspaceService = Depends(get_workspace),
    cases: CaseService = Depends(get_cases),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return cases.create_case(
        dataset_id,
        owner_username=user.username,
        title=body.title,
        transaction_refs=body.transaction_refs,
        account_ids=body.account_ids,
        evidence_refs=body.evidence_refs,
        initial_note=body.initial_note,
        case_status=body.status,
    )


@router.get(
    "/datasets/{dataset_id}/cases/{case_id}",
    summary="Get an investigation case with notes and audit history",
)
def get_case(
    dataset_id: str,
    case_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    cases: CaseService = Depends(get_cases),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return cases.get_case(dataset_id, case_id, username=user.username, role=user.role)


@router.patch(
    "/datasets/{dataset_id}/cases/{case_id}",
    summary="Update case status or link additional transactions/accounts/evidence",
)
def update_case(
    dataset_id: str,
    case_id: str,
    body: CaseUpdateRequest,
    workspace: WorkspaceService = Depends(get_workspace),
    cases: CaseService = Depends(get_cases),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return cases.update_case(
        dataset_id,
        case_id,
        actor_username=user.username,
        actor_role=user.role,
        case_status=body.status,
        add_transaction_refs=body.add_transaction_refs,
        add_account_ids=body.add_account_ids,
        add_evidence_refs=body.add_evidence_refs,
    )


@router.post(
    "/datasets/{dataset_id}/cases/{case_id}/notes",
    summary="Append an investigator note to a case",
)
def add_case_note(
    dataset_id: str,
    case_id: str,
    body: CaseNoteRequest,
    workspace: WorkspaceService = Depends(get_workspace),
    cases: CaseService = Depends(get_cases),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return cases.add_note(
        dataset_id,
        case_id,
        actor_username=user.username,
        actor_role=user.role,
        text=body.text,
    )


@router.get(
    "/datasets/{dataset_id}/cases/{case_id}/report.pdf",
    summary="Export a PDF investigation report for a case",
)
def export_case_pdf(
    dataset_id: str,
    case_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    cases: CaseService = Depends(get_cases),
    user: AuthUser = Depends(get_current_user),
) -> Response:
    meta = workspace.assert_dataset_access(dataset_id, user.username, user.role)
    case_data = cases.get_case(dataset_id, case_id, username=user.username, role=user.role)
    try:
        dash = workspace.get_dashboard_summary(dataset_id)
    except Exception:
        dash = None

    investigations: list[dict[str, Any]] = []
    for ref in case_data.get("transaction_refs") or []:
        try:
            investigations.append(workspace.get_single_investigation(dataset_id, ref))
        except Exception:
            pass

    account_details: list[dict[str, Any]] = []
    for aid in case_data.get("account_ids") or []:
        try:
            account_details.append(workspace.investigate_account(dataset_id, aid, max_hops=1, max_nodes=10))
        except Exception:
            pass

    pdf_bytes = build_investigation_pdf(
        dataset_meta=meta,
        dashboard_summary=dash,
        investigations=investigations,
        account_details=account_details,
        case_data=case_data,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="fintrace_{case_id}.pdf"'},
    )


@router.get(
    "/datasets/{dataset_id}/investigations/{transaction_ref}/report.pdf",
    summary="Export a PDF investigation report for a single transaction",
)
def export_transaction_pdf(
    dataset_id: str,
    transaction_ref: str,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> Response:
    meta = workspace.assert_dataset_access(dataset_id, user.username, user.role)
    inv = workspace.get_single_investigation(dataset_id, transaction_ref)
    try:
        dash = workspace.get_dashboard_summary(dataset_id)
    except Exception:
        dash = None

    account_details: list[dict[str, Any]] = []
    for aid in (inv.get("origin_account_id"), inv.get("destination_account_id")):
        if aid:
            try:
                account_details.append(workspace.investigate_account(dataset_id, aid, max_hops=1, max_nodes=10))
            except Exception:
                pass

    pdf_bytes = build_investigation_pdf(
        dataset_meta=meta,
        dashboard_summary=dash,
        investigations=[inv],
        account_details=account_details,
        case_data=None,
    )
    safe_ref = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in transaction_ref)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="fintrace_{safe_ref}.pdf"'},
    )

