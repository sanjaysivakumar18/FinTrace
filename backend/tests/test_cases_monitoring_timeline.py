"""Regression tests for Case Management, PDF Export, Model Monitoring, and Account Timeline."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app
from tests.test_api import (
    _CUSTOM_SYNTHETIC_MAPPING,
    _make_custom_synthetic_transactions_csv_bytes,
)


def _setup_client(tmp_path: Path) -> tuple[TestClient, TestClient, str]:
    settings = Settings(
        app_env="development",
        api_workspace_dir=str(tmp_path / "workspace"),
        models_dir=str(tmp_path / "models"),
        enable_demo_mode=False,
    )
    app = create_app(settings)
    app.state.auth.create_user("alice", "AlicePass!123", role="investigator")
    app.state.auth.create_user("bob", "BobPass!1234", role="investigator")

    alice = TestClient(app)
    a_tok = alice.post("/api/v1/auth/login", json={"username": "alice", "password": "AlicePass!123"}).json()["access_token"]
    alice.headers.update({"Authorization": f"Bearer {a_tok}"})

    bob = TestClient(app)
    b_tok = bob.post("/api/v1/auth/login", json={"username": "bob", "password": "BobPass!1234"}).json()["access_token"]
    bob.headers.update({"Authorization": f"Bearer {b_tok}"})

    csv_bytes = _make_custom_synthetic_transactions_csv_bytes()
    ds_id = alice.post(
        "/api/v1/datasets/upload",
        files={"file": ("synthetic.csv", csv_bytes, "text/csv")},
    ).json()["dataset_id"]

    # Validate + auto-train + analyze
    assert (
        alice.post(
            f"/api/v1/datasets/{ds_id}/validate",
            json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "auto_train": True},
        ).status_code
        == 200
    )
    an = alice.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "auto_train_if_missing": True, "max_investigation_rows": 20},
    ).json()
    assert alice.get(f"/api/v1/jobs/{an['job_id']}").json()["status"] == "completed"
    return alice, bob, ds_id


def test_case_management_isolation_notes_history_and_pdf_export(tmp_path: Path) -> None:
    alice, bob, ds_id = _setup_client(tmp_path)

    invs = alice.get(f"/api/v1/datasets/{ds_id}/investigations?limit=5").json()["items"]
    tx_ref = invs[0]["transaction_ref"]
    orig_id = invs[0]["origin_account_id"]

    # Create case
    c_res = alice.post(
        f"/api/v1/datasets/{ds_id}/cases",
        json={
            "title": f"Review {tx_ref}",
            "transaction_refs": [tx_ref],
            "account_ids": [orig_id],
            "initial_note": "Initial triage note",
        },
    )
    assert c_res.status_code == 201
    case = c_res.json()
    cid = case["case_id"]
    assert case["status"] == "Open"
    assert case["history"][0]["actor"] == "alice"

    # Update status & add note
    u_res = alice.patch(
        f"/api/v1/datasets/{ds_id}/cases/{cid}",
        json={"status": "Under Review"},
    )
    assert u_res.status_code == 200
    assert u_res.json()["status"] == "Under Review"

    n_res = alice.post(
        f"/api/v1/datasets/{ds_id}/cases/{cid}/notes",
        json={"text": "Escalated after graph review."},
    )
    assert n_res.status_code == 200
    assert len(n_res.json()["notes"]) == 2
    assert len(n_res.json()["history"]) == 3

    # Export Case PDF & Transaction PDF
    case_pdf = alice.get(f"/api/v1/datasets/{ds_id}/cases/{cid}/report.pdf")
    assert case_pdf.status_code == 200
    assert case_pdf.headers["content-type"] == "application/pdf"
    assert case_pdf.content.startswith(b"%PDF-1.4")
    assert b"%%EOF" in case_pdf.content

    tx_pdf = alice.get(f"/api/v1/datasets/{ds_id}/investigations/{tx_ref}/report.pdf")
    assert tx_pdf.status_code == 200
    assert tx_pdf.content.startswith(b"%PDF-1.4")

    # Cross-user isolation: bob cannot access alice's dataset, cases, or PDFs
    assert bob.get(f"/api/v1/datasets/{ds_id}/cases").status_code == 403
    assert bob.get(f"/api/v1/datasets/{ds_id}/cases/{cid}").status_code == 403
    assert bob.get(f"/api/v1/datasets/{ds_id}/cases/{cid}/report.pdf").status_code == 403


def test_model_monitoring_account_timeline_and_honest_pdf_when_no_ml(tmp_path: Path) -> None:
    alice, _, ds_id = _setup_client(tmp_path)

    # Model monitoring
    mon = alice.get(f"/api/v1/datasets/{ds_id}/monitoring")
    assert mon.status_code == 200
    m = mon.json()
    assert m["model_status"] == "active"
    assert m["prediction_distribution"]["total_investigated"] == 20
    assert m["drift_status"] == "computed"
    assert len(m["feature_drift"]) > 0

    # Chronological account timeline
    tl = alice.get(f"/api/v1/datasets/{ds_id}/accounts/ACC1001/timeline?limit=50")
    assert tl.status_code == 200
    tl_data = tl.json()
    assert tl_data["available"] is True
    assert tl_data["total_events"] > 0
    timestamps = [e["timestamp"] for e in tl_data["events"] if e["timestamp"]]
    assert timestamps == sorted(timestamps)
    assert all(e["direction"] in {"incoming", "outgoing"} for e in tl_data["events"])

    # Graph-only dataset PDF handles unavailable ML honestly
    csv_bytes = _make_custom_synthetic_transactions_csv_bytes()
    ds_no_ml = alice.post(
        "/api/v1/datasets/upload",
        files={"file": ("no_ml.csv", csv_bytes, "text/csv")},
    ).json()["dataset_id"]
    j = alice.post(
        f"/api/v1/datasets/{ds_no_ml}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "model_run_path": None, "max_investigation_rows": 10},
    ).json()
    assert alice.get(f"/api/v1/jobs/{j['job_id']}").json()["status"] == "completed"
    ref0 = alice.get(f"/api/v1/datasets/{ds_no_ml}/investigations?limit=1").json()["items"][0]["transaction_ref"]
    pdf_no_ml = alice.get(f"/api/v1/datasets/{ds_no_ml}/investigations/{ref0}/report.pdf")
    assert pdf_no_ml.status_code == 200
    assert pdf_no_ml.content.startswith(b"%PDF-1.4")

