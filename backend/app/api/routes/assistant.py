"""Protected private local AI Investigation Assistant endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.ai_assistant.assistant_service import LocalInvestigationAssistant
from app.api.deps import get_assistant, get_current_user, get_workspace
from app.api.schemas import AssistantQueryRequest, AssistantQueryResponse, AssistantStatusResponse
from app.security.auth import AuthUser
from app.services.workspace_service import WorkspaceService

router = APIRouter()


@router.get(
    "/assistant/status",
    response_model=AssistantStatusResponse,
    summary="Check local loopback Ollama status, models, and M4 setup recommendation",
)
def assistant_status(
    assistant: LocalInvestigationAssistant = Depends(get_assistant),
    user: AuthUser = Depends(get_current_user),
) -> AssistantStatusResponse:
    return AssistantStatusResponse(**assistant.get_status().to_dict())


@router.post(
    "/datasets/{dataset_id}/assistant/query",
    response_model=AssistantQueryResponse,
    summary="Ask grounded natural-language investigation questions using local evidence",
)
def query_assistant(
    dataset_id: str,
    body: AssistantQueryRequest,
    workspace: WorkspaceService = Depends(get_workspace),
    assistant: LocalInvestigationAssistant = Depends(get_assistant),
    user: AuthUser = Depends(get_current_user),
) -> AssistantQueryResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    try:
        answer = assistant.answer_query(
            workspace,
            dataset_id,
            body.query,
            transaction_ref=body.transaction_ref,
            compare_transaction_ref=body.compare_transaction_ref,
            account_id=body.account_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return AssistantQueryResponse(**answer.to_dict())
