"""Environment-driven application configuration for FraudMind."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed settings loaded from environment variables or backend/.env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Core application metadata
    app_env: Literal["development", "production"] = "development"
    app_name: str = "FinTrace API"
    app_version: str = "0.1.0"
    api_v1_prefix: str = "/api/v1"

    # Server defaults
    host: str = "127.0.0.1"
    port: int = 8000

    # Security (required in production; never hardcoded)
    secret_key: str = ""
    cors_origins: str = (
        "http://127.0.0.1:5173,http://localhost:5173,https://frontend-ten-lac-14.vercel.app"
    )

    # Future-phase connection settings (not connected in Phase 1)
    database_url: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""

    # Phase 6 API workspace & upload safety limits
    api_workspace_dir: str = str(_REPO_ROOT / "data" / "api_workspace")
    models_dir: str = str(_REPO_ROOT / "models")
    max_upload_bytes: int = 50 * 1024 * 1024  # 50 MiB default limit
    default_analysis_max_rows: int = 50_000
    default_investigation_rows: int = 100

    # Phase 9 local auth & session settings
    auth_enabled: bool = True
    session_ttl_minutes: int = 480

    # Dedicated isolated judge demo account & synthetic demo dataset
    enable_demo_mode: bool = True
    demo_username: str = "admin"
    demo_password: str = "login123"

    @field_validator("ollama_base_url")
    @classmethod
    def ensure_ollama_is_local(cls, value: str) -> str:
        """Enforce loopback-only access to Ollama for privacy and security."""
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in _LOOPBACK_HOSTS:
            raise ValueError(
                "OLLAMA_BASE_URL must point to a loopback address (127.0.0.1, localhost, or ::1)."
            )
        return value.rstrip("/")

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def cors_origin_list(self) -> list[str]:
        raw = (self.cors_origins or "").strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(o).strip().strip("'\"").rstrip("/") for o in parsed if str(o).strip()]
            except json.JSONDecodeError:
                pass
        return [
            origin.strip().strip("'\"").rstrip("/")
            for origin in raw.split(",")
            if origin.strip().strip("'\"")
        ]

    def validate_runtime(self) -> None:
        """Validate stricter configuration constraints required in production."""
        if self.is_production:
            if not self.secret_key:
                raise ValueError("SECRET_KEY must be set when APP_ENV=production.")
            if "*" in self.cors_origin_list:
                raise ValueError("CORS_ORIGINS cannot contain '*' when APP_ENV=production.")


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    settings = Settings()
    settings.validate_runtime()
    return settings

