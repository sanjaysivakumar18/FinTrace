"""Phase 9 security, authorization, persistence, and 10-step E2E tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.data_processing.dataset_loader import REQUIRED_RAW_COLUMNS
from app.data_processing.pipeline import run_canonical_pipeline
from app.main import create_app
from app.ml_engine.train import run_training


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="development",
        api_workspace_dir=str(tmp_path / "workspace"),
        models_dir=str(tmp_path / "models"),
        max_upload_bytes=2 * 1024 * 1024,
        ollama_base_url="http://127.0.0.1:11434",
    )


def _login_headers(client: TestClient, username: str, password: str) -> dict[str, str]:
    res = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _synthetic_paysim_bytes() -> bytes:
    rng = np.random.default_rng(77)
    rows = []
    for step in range(1, 21):
        for i in range(10):
            y = int((i == 0 and step % 2 == 0) or (i == 1 and step >= 17))
            amt = float(rng.uniform(4000, 8000) if y else rng.uniform(20, 150))
            old_o = float(amt if y else rng.uniform(300, 1500))
            rows.append(
                (
                    step,
                    "TRANSFER" if y else "PAYMENT",
                    amt,
                    f"C900{i % 5}",
                    old_o,
                    0.0 if y else old_o - amt,
                    f"C910{(i + 1) % 5}" if y else f"M900{i % 3}",
                    100.0,
                    100.0 + amt,
                    y,
                    0,
                )
            )
    buf = io.StringIO()
    pd.DataFrame(rows, columns=list(REQUIRED_RAW_COLUMNS)).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_auth_required_session_logout_and_dataset_authorization(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    app.state.auth.create_user("alice", "AlicePass!123", role="investigator")
    app.state.auth.create_user("bob", "BobPass!12345", role="investigator")
    app.state.auth.create_user("admin", "AdminPass!123", role="admin")
    client = TestClient(app)

    # /health stays public
    assert client.get("/api/v1/health").status_code == 200

    # Protected endpoints reject unauthenticated requests
    assert client.get("/api/v1/status").status_code == 401
    assert client.get("/api/v1/datasets").status_code == 401
    assert client.get("/api/v1/jobs").status_code == 401
    assert client.get("/api/v1/assistant/status").status_code == 401
    assert client.get("/api/v1/auth/me").status_code == 401

    # Invalid password rejected
    assert client.post("/api/v1/auth/login", json={"username": "alice", "password": "wrong"}).status_code == 401

    alice_h = _login_headers(client, "alice", "AlicePass!123")
    bob_h = _login_headers(client, "bob", "BobPass!12345")
    admin_h = _login_headers(client, "admin", "AdminPass!123")

    assert client.get("/api/v1/auth/me", headers=alice_h).json()["username"] == "alice"

    # Alice uploads a dataset
    up = client.post(
        "/api/v1/datasets/upload",
        headers=alice_h,
        files={"file": ("alice.csv", b"amount,lbl\n10,0\n20,1\n", "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    # Bob cannot list or access Alice's dataset (403)
    assert client.get("/api/v1/datasets", headers=bob_h).json() == []
    assert client.get(f"/api/v1/datasets/{ds_id}", headers=bob_h).status_code == 403

    # Admin can access Alice's dataset
    assert client.get(f"/api/v1/datasets/{ds_id}", headers=admin_h).status_code == 200

    # Logout revokes session token immediately
    assert client.post("/api/v1/auth/logout", headers=alice_h).status_code == 200
    assert client.get("/api/v1/auth/me", headers=alice_h).status_code == 401


def test_ten_step_e2e_workflow_and_backend_restart_persistence(tmp_path: Path) -> None:
    csv_bytes = _synthetic_paysim_bytes()
    raw_csv = tmp_path / "train.csv"
    raw_csv.write_bytes(csv_bytes)
    proc_dir = tmp_path / "proc"
    run_canonical_pipeline(raw_path=raw_csv, output_dir=proc_dir, adapter_name="paysim")
    model_res = run_training(
        proc_dir / "paysim_manifest.json",
        output_root=tmp_path / "models",
        mode="supervised",
        rf_n_estimators=15,
        rf_max_depth=5,
        random_state=42,
        run_id="e2e_model",
    )
    model_rel = str(Path(model_res["run_dir"]).relative_to(tmp_path / "models"))

    settings = _make_settings(tmp_path)
    app1 = create_app(settings)
    app1.state.auth.create_user("lead", "LeadInvestigator!1", role="admin")
    c1 = TestClient(app1)
    headers = _login_headers(c1, "lead", "LeadInvestigator!1")

    # 1. Upload dataset
    up = c1.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("e2e_paysim.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    # 2. Inspect schema
    assert "columns" in up.json()["inspection_report"]

    # 3. Validate dataset
    val = c1.post(
        f"/api/v1/datasets/{ds_id}/validate",
        headers=headers,
        json={"adapter_name": "paysim"},
    )
    assert val.status_code == 200 and val.json()["validation_report"]["is_valid"] is True

    # 4. Run analysis
    job_resp = c1.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        headers=headers,
        json={"adapter_name": "paysim", "model_run_path": model_rel, "max_investigation_rows": 20},
    )
    assert job_resp.status_code == 202
    job_id = job_resp.json()["job_id"]

    # 5. Track background job
    job = c1.get(f"/api/v1/jobs/{job_id}", headers=headers)
    assert job.status_code == 200 and job.json()["status"] == "completed"

    # Simulate FULL backend restart (fresh app instance, empty in-memory graph cache)
    app2 = create_app(settings)
    c2 = TestClient(app2)

    # Session token persisted across restart
    assert c2.get("/api/v1/auth/me", headers=headers).status_code == 200

    # 6. View dashboard after restart
    dash = c2.get(f"/api/v1/datasets/{ds_id}/dashboard/summary", headers=headers)
    assert dash.status_code == 200 and dash.json()["total_investigated_rows"] == 20

    # 7. View fraud alerts after restart
    alerts = c2.get(f"/api/v1/datasets/{ds_id}/alerts?limit=5", headers=headers)
    assert alerts.status_code == 200 and len(alerts.json()["items"]) == 5
    tx_ref = alerts.json()["items"][0]["transaction_ref"]

    # 8. Investigate transaction
    inv = c2.get(f"/api/v1/datasets/{ds_id}/investigations/{tx_ref}", headers=headers)
    assert inv.status_code == 200 and inv.json()["ml_explanation"]["available"] is True

    # 9. Investigate account graph (ego-graph lazily rebuilt from disk after restart!)
    acct_id = inv.json()["origin_account_id"]
    acct = c2.get(
        f"/api/v1/datasets/{ds_id}/graph/accounts/{acct_id}?max_hops=1&max_nodes=15",
        headers=headers,
    )
    assert acct.status_code == 200
    assert acct.json()["neighborhood"] is not None
    assert len(acct.json()["neighborhood"]["nodes"]) >= 1

    # 10. Ask AI assistant (graceful fallback if Ollama is offline)
    ans = c2.post(
        f"/api/v1/datasets/{ds_id}/assistant/query",
        headers=headers,
        json={"query": f"Why was {tx_ref} flagged?", "transaction_ref": tx_ref},
    )
    assert ans.status_code == 200
    assert ans.json()["evidence_refs"]


def test_safe_error_handler_hides_internal_details(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))

    @app.get("/api/v1/_boom_test")
    def boom() -> None:
        raise RuntimeError("SECRET_DB_PASSWORD_LEAK /internal/path")

    client = TestClient(app, raise_server_exceptions=False)
    res = client.get("/api/v1/_boom_test")
    assert res.status_code == 500
    assert res.json() == {"detail": "Internal server error."}
    assert "SECRET_DB_PASSWORD_LEAK" not in res.text

