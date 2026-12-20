"""FastAPI dependency helpers including authentication and authorization."""

from fastapi import Depends, Header, Request

from app.ai_assistant.assistant_service import LocalInvestigationAssistant
from app.security.auth import AuthService, AuthUser
from app.services.case_service import CaseService
from app.services.workspace_service import WorkspaceService


def get_workspace(request: Request) -> WorkspaceService:
    """Return the app-scoped WorkspaceService instance."""
    return request.app.state.workspace


def get_cases(request: Request) -> CaseService:
    """Return the app-scoped CaseService instance."""
    return request.app.state.cases


def get_assistant(request: Request) -> LocalInvestigationAssistant:
    """Return the app-scoped LocalInvestigationAssistant instance."""
    return request.app.state.assistant


def get_auth_service(request: Request) -> AuthService:
    """Return the app-scoped AuthService instance."""
    return request.app.state.auth


def extract_token(
    authorization: str | None = None,
    x_session_token: str | None = None,
) -> str | None:
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    if x_session_token:
        return x_session_token.strip()
    return None


def get_current_user(
    authorization: str | None = Header(default=None),
    x_session_token: str | None = Header(default=None),
    auth: AuthService = Depends(get_auth_service),
) -> AuthUser:
    """Require a valid session token on protected API endpoints."""
    token = extract_token(authorization, x_session_token)
    return auth.verify_token(token)
