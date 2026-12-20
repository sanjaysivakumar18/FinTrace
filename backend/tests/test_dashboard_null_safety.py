"""Regression tests for null, missing, and invalid dashboard summary payloads."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app


def _auth_client(tmp_path: Path) -> tuple[TestClient, str]:
    settings = Settings(
        app_env="development",
        api_workspace_dir=str(tmp_path / "workspace"),
        models_dir=str(tmp_path / "models"),
    )
    app = create_app(settings)
    app.state.auth.create_user("tester", "StrongTestPass!1", role="admin")
    client = TestClient(app)
    token = client.post(
        "/api/v1/auth/login",
        json={"username": "tester", "password": "StrongTestPass!1"},
    ).json()["access_token"]
    client.headers.update({"Authorization": f"Bearer {token}"})

    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("empty_check.csv", b"amount,lbl\n10,0\n20,1\n", "text/csv")},
    )
    assert up.status_code == 201
    return client, up.json()["dataset_id"]


def test_dashboard_summary_missing_returns_409(tmp_path: Path) -> None:
    client, ds_id = _auth_client(tmp_path)
    res = client.get(f"/api/v1/datasets/{ds_id}/dashboard/summary")
    assert res.status_code == 409
    assert "not been analyzed" in res.json()["detail"].lower()


def test_dashboard_summary_null_json_returns_500_without_crash(tmp_path: Path) -> None:
    client, ds_id = _auth_client(tmp_path)
    summary_file = tmp_path / "workspace" / "datasets" / ds_id / "analysis_summary.json"
    summary_file.write_text("null", encoding="utf-8")

    res = client.get(f"/api/v1/datasets/{ds_id}/dashboard/summary")
    assert res.status_code == 500
    assert "invalid or null" in res.json()["detail"].lower()

