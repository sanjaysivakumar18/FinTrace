"""Tests for the Phase 1 health-check endpoint and config guardrails."""

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app


def test_health_endpoint_returns_ok() -> None:
    app = create_app(Settings(app_env="development"))
    client = TestClient(app)

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "FinTrace API"
    assert payload["environment"] == "development"
    assert "version" in payload
    assert "timestamp" in payload


def test_production_requires_secret_key() -> None:
    settings = Settings(app_env="production", secret_key="")
    with pytest.raises(ValueError, match="SECRET_KEY"):
        settings.validate_runtime()


def test_production_disables_api_docs() -> None:
    settings = Settings(app_env="production", secret_key="test-only-not-a-real-secret")
    app = create_app(settings)
    client = TestClient(app)

    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_ollama_rejects_non_loopback_url() -> None:
    with pytest.raises(ValueError, match="loopback"):
        Settings(ollama_base_url="http://0.0.0.0:11434")


def test_cors_origins_normalization_and_preflight_login() -> None:
    settings = Settings(
        app_env="production",
        secret_key="test-only-not-a-real-secret",
        cors_origins=' "https://frontend-ten-lac-14.vercel.app/" , http://localhost:5173 ',
    )
    assert settings.cors_origin_list == [
        "https://frontend-ten-lac-14.vercel.app",
        "http://localhost:5173",
    ]

    app = create_app(settings)
    client = TestClient(app)

    preflight = client.options(
        "/api/v1/auth/login",
        headers={
            "Origin": "https://frontend-ten-lac-14.vercel.app",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )

    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "https://frontend-ten-lac-14.vercel.app"
    allow_headers = (preflight.headers.get("access-control-allow-headers") or "").lower()
    assert "authorization" in allow_headers
    assert "content-type" in allow_headers

