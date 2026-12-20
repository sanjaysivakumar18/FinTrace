"""Authentication and session management endpoints."""

from fastapi import APIRouter, Depends, Header, status

from app.api.deps import extract_token, get_auth_service, get_current_user
from app.api.schemas import AuthUserResponse, LoginRequest, LoginResponse
from app.security.auth import AuthService, AuthUser

router = APIRouter()


@router.post("/auth/login", response_model=LoginResponse, summary="Authenticate and create a session token")
def login(
    body: LoginRequest,
    auth: AuthService = Depends(get_auth_service),
) -> LoginResponse:
    token, user, expires_at = auth.authenticate(body.username, body.password)
    return LoginResponse(
        access_token=token,
        token_type="bearer",
        username=user.username,
        role=user.role,
        expires_at=expires_at,
    )


@router.post("/auth/logout", status_code=status.HTTP_200_OK, summary="Revoke the active session token")
def logout(
    authorization: str | None = Header(default=None),
    x_session_token: str | None = Header(default=None),
    auth: AuthService = Depends(get_auth_service),
) -> dict[str, str]:
    token = extract_token(authorization, x_session_token)
    auth.revoke_token(token)
    return {"status": "logged_out"}


@router.get("/auth/me", response_model=AuthUserResponse, summary="Return the authenticated user context")
def me(user: AuthUser = Depends(get_current_user)) -> AuthUserResponse:
    return AuthUserResponse(username=user.username, role=user.role)

