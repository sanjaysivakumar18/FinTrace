"""FastAPI application entry point for FraudMind."""

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.ai_assistant.assistant_service import LocalInvestigationAssistant
from app.ai_assistant.ollama_client import OllamaLocalClient
from app.api.router import api_router
from app.config.settings import Settings, get_settings
from app.security.auth import AuthService
from app.services.case_service import CaseService
from app.services.demo_seed import seed_demo_dataset_if_missing
from app.services.workspace_service import WorkspaceService

logger = logging.getLogger("fraudmind.api")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    resolved_settings.validate_runtime()

    # Expose interactive API docs only outside production by default.
    docs_url = None if resolved_settings.is_production else "/docs"
    redoc_url = None if resolved_settings.is_production else "/redoc"
    openapi_url = None if resolved_settings.is_production else "/openapi.json"

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Privacy-first local financial fraud intelligence backend integrating "
            "canonical data ingestion, ML detection, graph intelligence, SHAP "
            "explainability, transparent heuristic risk scoring, and local Ollama assistant."
        ),
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
    )
    application.state.workspace = WorkspaceService(resolved_settings)
    application.state.cases = CaseService(resolved_settings.api_workspace_dir)
    application.state.auth = AuthService(
        resolved_settings.api_workspace_dir,
        session_ttl_minutes=resolved_settings.session_ttl_minutes,
        auth_enabled=resolved_settings.auth_enabled,
    )
    application.state.assistant = LocalInvestigationAssistant(
        OllamaLocalClient(
            base_url=resolved_settings.ollama_base_url,
            configured_model=resolved_settings.ollama_model,
        )
    )

    @application.exception_handler(Exception)
    async def safe_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        # Never expose stack traces, internal filesystem paths, or secrets to clients.
        logger.warning("Unhandled error on %s %s: %s", request.method, request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    if resolved_settings.enable_demo_mode:
        demo_user = application.state.auth.ensure_demo_user(
            resolved_settings.demo_username,
            resolved_settings.demo_password,
        )
        if demo_user is not None:
            seed_demo_dataset_if_missing(
                application.state.workspace,
                owner_username=demo_user.username,
            )

    if resolved_settings.cors_origin_list:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.cors_origin_list,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "Accept",
                "X-Session-Token",
                "Origin",
                "X-Requested-With",
            ],
        )

    @application.get("/", include_in_schema=False)
    def root_health() -> dict[str, str]:
        return {"status": "ok", "service": resolved_settings.app_name}

    application.include_router(api_router, prefix=resolved_settings.api_v1_prefix)
    return application


app = create_app()
