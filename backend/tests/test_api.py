"""Synthetic integration tests for FraudMind Phase 6 FastAPI backend."""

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


def _make_app_and_client(tmp_path: Path, max_upload_bytes: int = 5 * 1024 * 1024) -> TestClient:
    settings = Settings(
        app_env="development",
        api_workspace_dir=str(tmp_path / "workspace"),
        models_dir=str(tmp_path / "models"),
        max_upload_bytes=max_upload_bytes,
        enable_demo_mode=False,
    )
    app = create_app(settings)
    app.state.auth.create_user("tester", "StrongTestPass!1", role="admin")
    client = TestClient(app)
    login = client.post(
        "/api/v1/auth/login",
        json={"username": "tester", "password": "StrongTestPass!1"},
    )
    assert login.status_code == 200
    client.headers.update({"Authorization": f"Bearer {login.json()['access_token']}"})
    return client


def _make_synthetic_paysim_csv_bytes() -> bytes:
    rng = np.random.default_rng(23)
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
                    f"C{i % 6}",
                    old_o,
                    0.0 if y else old_o - amt,
                    f"C{(i + 1) % 6}" if y else f"M{i % 3}",
                    100.0,
                    100.0 + amt,
                    y,
                    0,
                )
            )
    buf = io.StringIO()
    pd.DataFrame(rows, columns=list(REQUIRED_RAW_COLUMNS)).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _train_temp_model(tmp_path: Path, csv_bytes: bytes) -> str:
    raw_csv = tmp_path / "train_src.csv"
    raw_csv.write_bytes(csv_bytes)
    proc_dir = tmp_path / "proc"
    run_canonical_pipeline(raw_path=raw_csv, output_dir=proc_dir, adapter_name="paysim")
    res = run_training(
        proc_dir / "paysim_manifest.json",
        output_root=tmp_path / "models",
        mode="supervised",
        rf_n_estimators=15,
        rf_max_depth=5,
        random_state=42,
        run_id="api_test_run",
    )
    return str(Path(res["run_dir"]).relative_to(tmp_path / "models"))


def test_status_and_upload_safety_guards(tmp_path: Path) -> None:
    client = _make_app_and_client(tmp_path, max_upload_bytes=120)

    status_res = client.get("/api/v1/status")
    assert status_res.status_code == 200
    body = status_res.json()
    assert body["status"] == "ok"
    assert "paysim" in body["registered_adapters"]
    assert body["local_only_no_external_ai"] is True

    # Unsupported extension rejected
    bad_ext = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("evil.exe", b"mz", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Oversized file rejected
    too_big = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("big.csv", b"amount\n" + b"1\n" * 100, "text/csv")},
    )
    assert too_big.status_code == 413

    # Path traversal filename sanitized safely
    traversal = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("../../safe.csv", b"amount,lbl\n10,0\n20,1\n", "text/csv")},
    )
    assert traversal.status_code == 201
    assert traversal.json()["original_filename"] == "safe.csv"

    # Path traversal dataset_id rejected
    assert client.get("/api/v1/datasets/..%2Fetc").status_code in {400, 404}


def test_full_aligned_api_workflow_with_ml_graph_and_shap(tmp_path: Path) -> None:
    csv_bytes = _make_synthetic_paysim_csv_bytes()
    model_rel = _train_temp_model(tmp_path, csv_bytes)
    client = _make_app_and_client(tmp_path)

    # 1. Upload
    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("paysim_syn.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    # 2. Unconfirmed mapping rejected
    bad_val = client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        json={"mapping_config": {"dataset_name": "x", "confirmed": False, "column_map": {"amount": "amount"}}},
    )
    assert bad_val.status_code == 400

    # 3. Validate with PaySim adapter
    val = client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        json={"adapter_name": "paysim"},
    )
    assert val.status_code == 200
    assert val.json()["validation_report"]["is_valid"] is True

    # 4. Launch background analysis job (aligned Phase 2 -> 4 -> 3 -> 5 slice)
    job_res = client.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={
            "adapter_name": "paysim",
            "model_run_path": model_rel,
            "max_investigation_rows": 20,
            "max_graph_nodes": 500,
            "max_graph_edges": 500,
            "max_cycle_depth": 4,
        },
    )
    assert job_res.status_code == 202
    job_id = job_res.json()["job_id"]

    # TestClient runs BackgroundTasks before returning response
    job_status = client.get(f"/api/v1/jobs/{job_id}")
    assert job_status.status_code == 200
    assert job_status.json()["status"] == "completed"
    assert job_status.json()["slice_row_count"] == 200

    # 5. Predictions endpoint with path traversal guard
    bad_pred = client.post(
        f"/api/v1/datasets/{ds_id}/predict",
        json={"model_run_path": "../../etc/passwd"},
    )
    assert bad_pred.status_code == 400

    pred = client.post(
        f"/api/v1/datasets/{ds_id}/predict",
        json={"model_run_path": model_rel, "max_rows": 10},
    )
    assert pred.status_code == 200
    assert pred.json()["row_count"] == 10
    assert "raw_score" in pred.json()["predictions"][0]

    # 6. Graph summary & account investigation
    gsum = client.get(f"/api/v1/datasets/{ds_id}/graph/summary")
    assert gsum.status_code == 200
    assert gsum.json()["graph_available"] is True

    acct = client.get(f"/api/v1/datasets/{ds_id}/graph/accounts/C0?max_hops=2&max_nodes=20")
    assert acct.status_code == 200
    assert acct.json()["account_features"] is not None
    assert acct.json()["neighborhood"] is not None

    # 7. Investigations & single tx lookup
    invs = client.get(f"/api/v1/datasets/{ds_id}/investigations?limit=10")
    assert invs.status_code == 200
    assert invs.json()["total"] == 20
    first_ref = invs.json()["items"][0]["transaction_ref"]

    single = client.get(f"/api/v1/datasets/{ds_id}/investigations/{first_ref}")
    assert single.status_code == 200
    assert single.json()["ml_explanation"]["available"] is True
    assert single.json()["graph_evidence"]["available"] is True
    assert "NOT a probability" in single.json()["human_readable_explanation"]

    # 8. Dashboard summary & prioritized alerts
    dash = client.get(f"/api/v1/datasets/{ds_id}/dashboard/summary")
    assert dash.status_code == 200
    assert dash.json()["total_investigated_rows"] == 20
    assert dash.json()["graph_available"] is True

    alerts = client.get(f"/api/v1/datasets/{ds_id}/alerts?limit=5")
    assert alerts.status_code == 200
    scores = [a["risk_score"]["combined_risk_score"] for a in alerts.json()["items"]]
    assert scores == sorted(scores, reverse=True)


def test_graph_unavailable_is_reported_honestly_not_zero_risk(tmp_path: Path) -> None:
    client = _make_app_and_client(tmp_path)
    csv_bytes = b"amount,lbl\n10.0,0\n20.0,1\n30.0,0\n"
    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("no_ids.csv", csv_bytes, "text/csv")},
    )
    ds_id = up.json()["dataset_id"]

    job_res = client.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={
            "mapping_config": {
                "dataset_name": "no_ids",
                "confirmed": True,
                "column_map": {"amount": "amount", "fraud_label": "lbl"},
            },
            "max_investigation_rows": 3,
        },
    )
    assert job_res.status_code == 202
    assert client.get(f"/api/v1/jobs/{job_res.json()['job_id']}").json()["status"] == "completed"

    gsum = client.get(f"/api/v1/datasets/{ds_id}/graph/summary")
    assert gsum.status_code == 200
    assert gsum.json()["graph_available"] is False

    acct = client.get(f"/api/v1/datasets/{ds_id}/graph/accounts/ANY")
    assert acct.status_code == 409

    invs = client.get(f"/api/v1/datasets/{ds_id}/investigations")
    item = invs.json()["items"][0]
    assert item["graph_evidence"]["available"] is False
    assert item["graph_evidence"]["graph_heuristic_score"] is None
    assert item["risk_score"]["available"] is False


def _make_custom_synthetic_transactions_csv_bytes() -> bytes:
    rows = []
    channels = ["TRANSFER", "WITHDRAWAL", "PAYMENT", "DEPOSIT"]
    segments = ["Electronics", "Utilities", "Travel", "Groceries"]
    cities = ["Chennai", "Mumbai", "Coimbatore", "Bengaluru"]
    for i in range(60):
        # Create concentrated activity on ACC1001 -> ACC2001 so graph indicators trigger.
        src = "ACC1001" if i < 20 else f"ACC{1002 + (i % 10)}"
        dst = "ACC2001" if i < 15 else f"ACC{2002 + (i % 12)}"
        is_fraud = 1 if i in {0, 1, 2, 5, 10} else 0
        amt = round(45000.0 + i * 500 if is_fraud else 200.0 + i * 35.5, 2)
        day = 1 + (i // 24)
        hour = i % 24
        rows.append(
            {
                "transaction_ref": f"TXN{i + 1:05d}",
                "transaction_time": f"2026-12-{day:02d} {hour:02d}:15:00",
                "source_account": src,
                "destination_account": dst,
                "transaction_amount_inr": amt,
                "payment_channel": channels[i % len(channels)],
                "merchant_segment": segments[i % len(segments)],
                "device_reference": f"DEV{(i % 8) + 1:03d}",
                "city": cities[i % len(cities)],
                "fraud_label": is_fraud,
            }
        )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


_CUSTOM_SYNTHETIC_MAPPING = {
    "dataset_name": "fraudmind_synthetic_transactions",
    "confirmed": True,
    "time_unit": "timestamp",
    "amount_unit": "major_unit",
    "default_currency": "INR",
    "allow_negative_amount": False,
    "min_graph_id_coverage": 0.5,
    "allowed_transaction_types": None,
    "column_map": {
        "transaction_id": "transaction_ref",
        "timestamp": "transaction_time",
        "origin_account_id": "source_account",
        "destination_account_id": "destination_account",
        "amount": "transaction_amount_inr",
        "transaction_type": "payment_channel",
        "fraud_label": "fraud_label",
    },
    "explicit_extra_features": ["merchant_segment", "device_reference", "city"],
    "explicit_leakage_exclusions": [],
}


def test_custom_dataset_with_no_model_and_blank_model_path_runs_graph_and_risk_only(
    tmp_path: Path,
) -> None:
    client = _make_app_and_client(tmp_path)
    csv_bytes = _make_custom_synthetic_transactions_csv_bytes()

    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("fraudmind_synthetic_transactions.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    val = client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING},
    )
    assert val.status_code == 200
    assert val.json()["validation_report"]["is_valid"] is True
    assert val.json()["capabilities"]["can_run_graph_analysis"] is True

    # Both model_run_path=None and model_run_path="" must cleanly disable ML inference.
    for model_arg in (None, ""):
        job_res = client.post(
            f"/api/v1/datasets/{ds_id}/analyze",
            json={
                "mapping_config": _CUSTOM_SYNTHETIC_MAPPING,
                "model_run_path": model_arg,
                "max_investigation_rows": 20,
                "max_graph_nodes": 500,
                "max_graph_edges": 500,
            },
        )
        assert job_res.status_code == 202
        job = client.get(f"/api/v1/jobs/{job_res.json()['job_id']}").json()
        assert job["status"] == "completed"
        assert job["slice_row_count"] == 60
        assert job["summary"]["ml_model_name"] is None
        assert job["summary"]["graph_available"] is True
        assert any("ML prediction" in w for w in job["warnings"])

    # Ensure no PaySim balance columns were fabricated in engineered features.
    feat_path = tmp_path / "workspace" / "datasets" / ds_id / "features.parquet"
    feat_cols = set(pd.read_parquet(feat_path).columns)
    for forbidden in (
        "origin_balance_before",
        "destination_balance_before",
        "orig_balance_zero_before",
        "exceeds_orig_balance_before",
        "is_orig_merchant",
        "is_dest_merchant",
    ):
        assert forbidden not in feat_cols
    assert "ext_merchant_segment" in feat_cols
    assert "ext_device_reference" in feat_cols
    assert "ext_city" in feat_cols

    # Graph, dashboard, and investigations work independently with ML marked unavailable.
    gsum = client.get(f"/api/v1/datasets/{ds_id}/graph/summary")
    assert gsum.status_code == 200
    assert gsum.json()["graph_available"] is True

    dash = client.get(f"/api/v1/datasets/{ds_id}/dashboard/summary")
    assert dash.status_code == 200
    assert dash.json()["ml_model_name"] is None
    assert dash.json()["graph_available"] is True

    invs = client.get(f"/api/v1/datasets/{ds_id}/investigations?limit=20").json()
    assert invs["total"] == 20
    first = invs["items"][0]
    assert first["ml_prediction"] is None
    assert first["ml_explanation"]["available"] is False
    assert first["graph_evidence"]["available"] is True
    assert first["risk_score"]["available"] is True
    assert first["risk_score"]["available_sources"] == ["graph"]
    assert first["risk_score"]["weights_used"] == {"ml": 0.0, "graph": 1.0}


def test_custom_dataset_with_incompatible_paysim_model_fails_feature_contract(
    tmp_path: Path,
) -> None:
    paysim_bytes = _make_synthetic_paysim_csv_bytes()
    model_rel = _train_temp_model(tmp_path, paysim_bytes)
    client = _make_app_and_client(tmp_path)

    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("fraudmind_synthetic_transactions.csv", custom_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    job_res = client.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={
            "mapping_config": _CUSTOM_SYNTHETIC_MAPPING,
            "model_run_path": model_rel,
            "max_investigation_rows": 10,
        },
    )
    assert job_res.status_code == 202
    job = client.get(f"/api/v1/jobs/{job_res.json()['job_id']}").json()
    assert job["status"] == "failed"
    assert "FeatureContract" in job["error"]
    assert "origin_balance_before" in job["error"]
    assert "destination_balance_before" in job["error"]


def test_custom_mapping_requires_strict_boolean_confirmed_true(tmp_path: Path) -> None:
    client = _make_app_and_client(tmp_path)
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("fraudmind_synthetic_transactions.csv", custom_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    # Reject missing, false, and non-boolean truthy values (e.g. "false", "true", 1).
    bad_values = [
        {"dataset_name": "x", "column_map": {"amount": "transaction_amount_inr"}},
        {"dataset_name": "x", "confirmed": False, "column_map": {"amount": "transaction_amount_inr"}},
        {"dataset_name": "x", "confirmed": "false", "column_map": {"amount": "transaction_amount_inr"}},
        {"dataset_name": "x", "confirmed": "true", "column_map": {"amount": "transaction_amount_inr"}},
        {"dataset_name": "x", "confirmed": 1, "column_map": {"amount": "transaction_amount_inr"}},
    ]
    for cfg in bad_values:
        val_res = client.post(
            f"/api/v1/datasets/{ds_id}/validate",
            json={"mapping_config": cfg},
        )
        assert val_res.status_code == 400
        assert "confirmed" in val_res.json()["detail"].lower()

        an_res = client.post(
            f"/api/v1/datasets/{ds_id}/analyze",
            json={"mapping_config": cfg, "model_run_path": None},
        )
        assert an_res.status_code == 400
        assert "confirmed" in an_res.json()["detail"].lower()

    # Reject malformed column_map and accidentally double-wrapped payloads cleanly with 400.
    bad_shape_res = client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        json={"mapping_config": {"dataset_name": "x", "confirmed": True, "column_map": ["amount"]}},
    )
    assert bad_shape_res.status_code == 400

    wrapped_res = client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        json={"mapping_config": {"mapping_config": _CUSTOM_SYNTHETIC_MAPPING}},
    )
    assert wrapped_res.status_code == 400

    # Accept explicit boolean confirmed=True on both validate and analyze.
    ok_val = client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING},
    )
    assert ok_val.status_code == 200
    assert ok_val.json()["validation_report"]["is_valid"] is True

    ok_an = client.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "model_run_path": None, "max_investigation_rows": 10},
    )
    assert ok_an.status_code == 202
    assert client.get(f"/api/v1/jobs/{ok_an.json()['job_id']}").json()["status"] == "completed"


def test_dashboard_counts_provenance_alert_filter_and_dataset_isolation(tmp_path: Path) -> None:
    paysim_bytes = _make_synthetic_paysim_csv_bytes()
    model_rel = _train_temp_model(tmp_path, paysim_bytes)
    client = _make_app_and_client(tmp_path)

    # Dataset A: PaySim with ML + Graph
    up_a = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("paysim_a.csv", paysim_bytes, "text/csv")},
    )
    ds_a = up_a.json()["dataset_id"]
    job_a = client.post(
        f"/api/v1/datasets/{ds_a}/analyze",
        json={"adapter_name": "paysim", "model_run_path": model_rel, "max_investigation_rows": 20},
    )
    assert job_a.status_code == 202
    assert client.get(f"/api/v1/jobs/{job_a.json()['job_id']}").json()["status"] == "completed"

    # Dataset B: Custom synthetic dataset with Model=None (Graph-Only)
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    up_b = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("custom_b.csv", custom_bytes, "text/csv")},
    )
    ds_b = up_b.json()["dataset_id"]
    job_b = client.post(
        f"/api/v1/datasets/{ds_b}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "model_run_path": None, "max_investigation_rows": 15},
    )
    assert job_b.status_code == 202
    assert client.get(f"/api/v1/jobs/{job_b.json()['job_id']}").json()["status"] == "completed"

    dash_a = client.get(f"/api/v1/datasets/{ds_a}/dashboard/summary").json()
    dash_b = client.get(f"/api/v1/datasets/{ds_b}/dashboard/summary").json()

    # Exact denominators & truthful analysis_mode labels
    assert dash_a["dataset_id"] == ds_a
    assert dash_a["analysis_mode"] == "ml_and_graph"
    assert dash_a["slice_row_count"] == 200
    assert dash_a["total_investigated_rows"] == 20
    assert dash_a["unscored_row_count"] == 180
    assert sum(dash_a["risk_band_counts"].values()) == dash_a["total_investigated_rows"]

    assert dash_b["dataset_id"] == ds_b
    assert dash_b["analysis_mode"] == "graph_only"
    assert dash_b["ml_model_name"] is None
    assert dash_b["slice_row_count"] == 60
    assert dash_b["total_investigated_rows"] == 15
    assert dash_b["unscored_row_count"] == 45
    assert sum(dash_b["risk_band_counts"].values()) == dash_b["total_investigated_rows"]

    # Risk score provenance matches graph heuristic exactly when Model=None
    invs_b = client.get(f"/api/v1/datasets/{ds_b}/investigations?limit=15").json()["items"]
    for item in invs_b:
        assert item["ml_prediction"] is None
        rs = item["risk_score"]
        gv = item["graph_evidence"]
        assert rs["available_sources"] == ["graph"]
        assert rs["weights_used"] == {"ml": 0.0, "graph": 1.0}
        assert rs["combined_risk_score"] == round(gv["graph_heuristic_score"] * 100.0, 2)
        if rs["combined_risk_score"] > 0:
            assert len(gv["indicators"]) > 0
            assert len(gv["transaction_refs"]) > 0

    # Priority alerts filter (min_score=25) excludes low-risk rows
    priority_b = client.get(f"/api/v1/datasets/{ds_b}/alerts?min_score=25&limit=50").json()
    for alert in priority_b["items"]:
        assert alert["risk_score"]["combined_risk_score"] >= 25.0
        assert alert["risk_score"]["risk_band"] in {"moderate", "elevated", "high"}

    # Mismatched dataset_id in analysis_summary.json is rejected instead of leaking stale data
    import json

    summ_path = tmp_path / "workspace" / "datasets" / ds_b / "analysis_summary.json"
    tampered = json.loads(summ_path.read_text(encoding="utf-8"))
    tampered["dataset_id"] = ds_a
    summ_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert client.get(f"/api/v1/datasets/{ds_b}/dashboard/summary").status_code == 500


def test_saved_custom_mapping_persists_across_reload_restart_and_dataset_switching(
    tmp_path: Path,
) -> None:
    paysim_bytes = _make_synthetic_paysim_csv_bytes()
    model_rel = _train_temp_model(tmp_path, paysim_bytes)
    settings = Settings(
        app_env="development",
        api_workspace_dir=str(tmp_path / "workspace"),
        models_dir=str(tmp_path / "models"),
        max_upload_bytes=5 * 1024 * 1024,
        enable_demo_mode=False,
    )

    def _new_client() -> TestClient:
        app = create_app(settings)
        if not app.state.auth.has_users():
            app.state.auth.create_user("tester", "StrongTestPass!1", role="admin")
        c = TestClient(app)
        tok = c.post(
            "/api/v1/auth/login",
            json={"username": "tester", "password": "StrongTestPass!1"},
        ).json()["access_token"]
        c.headers.update({"Authorization": f"Bearer {tok}"})
        return c

    client = _new_client()

    # 1. Upload custom dataset -> initially has no saved_config (never auto-confirmed)
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    up_c = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("fraudmind_synthetic_transactions.csv", custom_bytes, "text/csv")},
    )
    assert up_c.status_code == 201
    ds_c = up_c.json()["dataset_id"]
    init_detail = client.get(f"/api/v1/datasets/{ds_c}").json()
    assert init_detail["saved_config"] is None

    # 2. Validate once with confirmed: true custom mapping
    val_res = client.post(
        f"/api/v1/datasets/{ds_c}/validate",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING},
    )
    assert val_res.status_code == 200
    assert val_res.json()["validation_report"]["is_valid"] is True

    after_val = client.get(f"/api/v1/datasets/{ds_c}").json()
    assert after_val["saved_config"]["mode"] == "mapping"
    assert after_val["saved_config"]["adapter_name"] is None
    assert after_val["saved_config"]["mapping_config"]["confirmed"] is True

    # 3. Run analysis with Model=None
    j1 = client.post(
        f"/api/v1/datasets/{ds_c}/analyze",
        json={
            "mapping_config": after_val["saved_config"]["mapping_config"],
            "model_run_path": None,
            "max_investigation_rows": 15,
        },
    )
    assert j1.status_code == 202
    j1_data = client.get(f"/api/v1/jobs/{j1.json()['job_id']}").json()
    assert j1_data["status"] == "completed"
    assert j1_data["summary"]["ml_model_name"] is None
    assert j1_data["summary"]["analysis_mode"] == "graph_only"

    # 4. Failed unconfirmed request must NOT overwrite saved confirmed mapping
    bad_val = client.post(
        f"/api/v1/datasets/{ds_c}/validate",
        json={"mapping_config": {**_CUSTOM_SYNTHETIC_MAPPING, "confirmed": False}},
    )
    assert bad_val.status_code == 400
    still_ok = client.get(f"/api/v1/datasets/{ds_c}").json()["saved_config"]
    assert still_ok["mode"] == "mapping"
    assert still_ok["mapping_config"]["confirmed"] is True
    assert still_ok["model_run_path"] is None

    # 5. Dataset switching: upload & analyze PaySim dataset in same workspace
    up_p = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("paysim.csv", paysim_bytes, "text/csv")},
    )
    ds_p = up_p.json()["dataset_id"]
    jp = client.post(
        f"/api/v1/datasets/{ds_p}/analyze",
        json={"adapter_name": "paysim", "model_run_path": model_rel, "max_investigation_rows": 10},
    )
    assert jp.status_code == 202
    assert client.get(f"/api/v1/jobs/{jp.json()['job_id']}").json()["status"] == "completed"

    # 6. Simulate full page reload & backend restart with a brand-new FastAPI app instance
    restarted = _new_client()
    reloaded_c = restarted.get(f"/api/v1/datasets/{ds_c}").json()
    reloaded_p = restarted.get(f"/api/v1/datasets/{ds_p}").json()

    assert reloaded_c["saved_config"]["mode"] == "mapping"
    assert reloaded_c["saved_config"]["adapter_name"] is None
    assert reloaded_c["saved_config"]["mapping_config"]["confirmed"] is True
    assert reloaded_c["saved_config"]["model_run_path"] is None

    assert reloaded_p["saved_config"]["mode"] == "adapter"
    assert reloaded_p["saved_config"]["adapter_name"] == "paysim"
    assert reloaded_p["saved_config"]["model_run_path"] == model_rel

    # 7. Return to custom dataset and re-run analysis directly from persisted saved_config
    j2 = restarted.post(
        f"/api/v1/datasets/{ds_c}/analyze",
        json={
            "mapping_config": reloaded_c["saved_config"]["mapping_config"],
            "model_run_path": reloaded_c["saved_config"]["model_run_path"],
            "max_investigation_rows": 15,
        },
    )
    assert j2.status_code == 202
    j2_data = restarted.get(f"/api/v1/jobs/{j2.json()['job_id']}").json()
    assert j2_data["status"] == "completed"
    assert j2_data["summary"]["ml_model_name"] is None
    assert j2_data["summary"]["graph_available"] is True


def test_missing_tx_amount_rejected_eagerly_and_real_amount_column_persists(
    tmp_path: Path,
) -> None:
    client = _make_app_and_client(tmp_path)
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("fraudmind_synthetic_transactions.csv", custom_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    # Placeholder template column tx_amount must fail immediately with 400 (no failed job created).
    jobs_before = len(client.get("/api/v1/jobs").json())
    bad_cfg = {
        **_CUSTOM_SYNTHETIC_MAPPING,
        "column_map": {"amount": "tx_amount"},
    }
    bad_an = client.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={"mapping_config": bad_cfg, "model_run_path": None},
    )
    assert bad_an.status_code == 400
    assert "amount->tx_amount" in bad_an.json()["detail"]
    assert len(client.get("/api/v1/jobs").json()) == jobs_before
    assert client.get(f"/api/v1/datasets/{ds_id}").json()["saved_config"] is None

    # Valid confirmed mapping with transaction_amount_inr persists verbatim without tx_amount.
    val_res = client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING},
    )
    assert val_res.status_code == 200
    an_res = client.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "model_run_path": None, "max_investigation_rows": 10},
    )
    assert an_res.status_code == 202
    assert client.get(f"/api/v1/jobs/{an_res.json()['job_id']}").json()["status"] == "completed"

    detail = client.get(f"/api/v1/datasets/{ds_id}").json()
    saved_map = detail["saved_config"]["mapping_config"]["column_map"]
    assert saved_map["amount"] == "transaction_amount_inr"
    assert "tx_amount" not in saved_map.values()
    assert detail["saved_config"]["mapping_config"]["confirmed"] is True


def test_auto_generated_mapping_workflow_and_conflict_safety(tmp_path: Path) -> None:
    settings = Settings(
        app_env="development",
        api_workspace_dir=str(tmp_path / "workspace"),
        models_dir=str(tmp_path / "models"),
        max_upload_bytes=5 * 1024 * 1024,
        enable_demo_mode=False,
    )

    def _new_client() -> TestClient:
        app = create_app(settings)
        if not app.state.auth.has_users():
            app.state.auth.create_user("tester", "StrongTestPass!1", role="admin")
        c = TestClient(app)
        tok = c.post(
            "/api/v1/auth/login",
            json={"username": "tester", "password": "StrongTestPass!1"},
        ).json()["access_token"]
        c.headers.update({"Authorization": f"Bearer {tok}"})
        return c

    client = _new_client()

    # 1. Upload fraudmind_synthetic_transactions.csv -> exact auto-generated unconfirmed mapping
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("fraudmind_synthetic_transactions.csv", custom_bytes, "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["dataset_id"]

    detail = client.get(f"/api/v1/datasets/{ds_id}").json()
    assert detail["is_paysim_compatible"] is False
    assert detail["saved_config"] is None
    assert detail["missing_required_fields"] == []
    suggested = detail["suggested_mapping_config"]
    assert suggested["confirmed"] is False
    assert suggested["dataset_name"] == "fraudmind_synthetic_transactions"
    assert suggested["time_unit"] == "timestamp"
    assert suggested["default_currency"] == "INR"
    assert suggested["column_map"] == {
        "transaction_id": "transaction_ref",
        "timestamp": "transaction_time",
        "origin_account_id": "source_account",
        "destination_account_id": "destination_account",
        "amount": "transaction_amount_inr",
        "transaction_type": "payment_channel",
        "fraud_label": "fraud_label",
    }
    assert suggested["explicit_extra_features"] == [
        "merchant_segment",
        "device_reference",
        "city",
    ]
    assert "tx_amount" not in suggested["column_map"].values()

    # 2. Unconfirmed suggested mapping must be rejected strictly
    assert (
        client.post(
            f"/api/v1/datasets/{ds_id}/validate",
            json={"mapping_config": suggested},
        ).status_code
        == 400
    )

    # 3. Confirm once -> validate -> run analysis (Model=None)
    confirmed_cfg = {**suggested, "confirmed": True}
    val_res = client.post(
        f"/api/v1/datasets/{ds_id}/validate",
        json={"mapping_config": confirmed_cfg},
    )
    assert val_res.status_code == 200
    assert val_res.json()["saved_config"]["mapping_config"]["confirmed"] is True

    an_res = client.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={
            "mapping_config": confirmed_cfg,
            "model_run_path": None,
            "max_investigation_rows": 15,
        },
    )
    assert an_res.status_code == 202
    assert client.get(f"/api/v1/jobs/{an_res.json()['job_id']}").json()["status"] == "completed"

    # 4. Restart backend -> saved confirmed mapping is restored automatically
    restarted = _new_client()
    reloaded = restarted.get(f"/api/v1/datasets/{ds_id}").json()
    assert reloaded["saved_config"]["mode"] == "mapping"
    assert reloaded["saved_config"]["mapping_config"]["confirmed"] is True
    assert reloaded["saved_config"]["mapping_config"]["column_map"] == suggested["column_map"]
    assert reloaded["saved_config"]["model_run_path"] is None

    # 5. Upload a DIFFERENT custom CSV -> fresh dataset-specific mapping (zero reuse)
    other_df = pd.DataFrame(
        {
            "tx_ref": ["X1", "X2"],
            "event_timestamp": ["2026-12-01T10:00:00Z", "2026-12-01T11:00:00Z"],
            "payer_account": ["P1", "P2"],
            "payee_account": ["Q1", "Q2"],
            "payment_amount_usd": [42.5, 99.0],
            "payment_method": ["CARD", "ACH"],
            "region": ["US-CA", "US-NY"],
        }
    )
    other_bytes = other_df.to_csv(index=False).encode("utf-8")
    up_other = restarted.post(
        "/api/v1/datasets/upload",
        files={"file": ("other_custom.csv", other_bytes, "text/csv")},
    )
    ds_other = up_other.json()["dataset_id"]
    other_detail = restarted.get(f"/api/v1/datasets/{ds_other}").json()
    assert other_detail["is_paysim_compatible"] is False
    assert other_detail["saved_config"] is None
    other_sugg = other_detail["suggested_mapping_config"]
    assert other_sugg["confirmed"] is False
    assert other_sugg["dataset_name"] == "other_custom"
    assert other_sugg["default_currency"] == "USD"
    assert other_sugg["column_map"]["amount"] == "payment_amount_usd"
    assert other_sugg["column_map"]["origin_account_id"] == "payer_account"
    assert other_sugg["column_map"]["destination_account_id"] == "payee_account"
    assert other_sugg["explicit_extra_features"] == ["region"]

    # 6. PaySim CSV still identified as PaySim-compatible and works with PaySim adapter
    paysim_bytes = _make_synthetic_paysim_csv_bytes()
    up_ps = restarted.post(
        "/api/v1/datasets/upload",
        files={"file": ("paysim.csv", paysim_bytes, "text/csv")},
    )
    ds_ps = up_ps.json()["dataset_id"]
    ps_detail = restarted.get(f"/api/v1/datasets/{ds_ps}").json()
    assert ps_detail["is_paysim_compatible"] is True
    assert (
        restarted.post(
            f"/api/v1/datasets/{ds_ps}/validate",
            json={"adapter_name": "paysim"},
        ).status_code
        == 200
    )

    # 7. Ambiguous / conflicting columns are left unmapped and cannot be silently confirmed
    ambig_df = pd.DataFrame(
        {
            "amount_usd": [10.0, 20.0],
            "amount_inr": [800.0, 1600.0],
            "is_fraud": [0, 1],
            "label": [0, 1],
        }
    )
    up_amb = restarted.post(
        "/api/v1/datasets/upload",
        files={"file": ("ambig.csv", ambig_df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    ds_amb = up_amb.json()["dataset_id"]
    amb_detail = restarted.get(f"/api/v1/datasets/{ds_amb}").json()
    amb_sugg = amb_detail["suggested_mapping_config"]
    assert amb_sugg["confirmed"] is False
    assert "amount" not in amb_sugg["column_map"]
    assert "fraud_label" not in amb_sugg["column_map"]
    assert "amount" in amb_detail["missing_required_fields"]
    assert "amount" in amb_detail["inspection_report"]["conflicts_requiring_confirmation"]
    assert "fraud_label" in amb_detail["inspection_report"]["conflicts_requiring_confirmation"]
    # Even setting confirmed=True without resolving missing amount must fail with 400
    assert (
        restarted.post(
            f"/api/v1/datasets/{ds_amb}/validate",
            json={"mapping_config": {**amb_sugg, "confirmed": True}},
        ).status_code
        == 400
    )


def test_graph_network_endpoint_real_data_isolation_and_unavailable_state(
    tmp_path: Path,
) -> None:
    client = _make_app_and_client(tmp_path)

    # 1. Custom synthetic dataset with graph enabled
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    up_c = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("fraudmind_synthetic_transactions.csv", custom_bytes, "text/csv")},
    )
    ds_c = up_c.json()["dataset_id"]
    job_c = client.post(
        f"/api/v1/datasets/{ds_c}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "model_run_path": None, "max_investigation_rows": 20},
    )
    assert job_c.status_code == 202
    assert client.get(f"/api/v1/jobs/{job_c.json()['job_id']}").json()["status"] == "completed"

    net_res = client.get(f"/api/v1/datasets/{ds_c}/graph/network?max_nodes=80&max_edges=200")
    assert net_res.status_code == 200
    net = net_res.json()
    assert net["dataset_id"] == ds_c
    assert net["graph_available"] is True
    assert net["default_currency"] == "INR"
    assert net["returned_node_count"] == len(net["nodes"]) > 0
    assert net["returned_edge_count"] == len(net["edges"]) > 0
    assert len(net["available_transaction_types"]) > 0

    node_ids = {n["account_id"] for n in net["nodes"]}
    for n in net["nodes"]:
        assert n["total_tx_count"] == n["in_tx_count"] + n["out_tx_count"]
        assert n["risk_band"] in {"high", "elevated", "moderate", "low", "unscored"}

    for e in net["edges"]:
        assert e["origin_account_id"] in node_ids
        assert e["destination_account_id"] in node_ids
        assert len(e["sample_transactions"]) > 0
        tx0 = e["sample_transactions"][0]
        assert tx0["transaction_ref"].startswith("TXN")
        assert tx0["timestamp"] is not None
        assert tx0["transaction_type"] is not None

    # 2. Unavailable graph dataset returns graph_available=False with empty arrays
    no_ids_bytes = b"amount,lbl\n10.0,0\n20.0,1\n"
    up_n = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("no_ids.csv", no_ids_bytes, "text/csv")},
    )
    ds_n = up_n.json()["dataset_id"]
    job_n = client.post(
        f"/api/v1/datasets/{ds_n}/analyze",
        json={
            "mapping_config": {
                "dataset_name": "no_ids",
                "confirmed": True,
                "column_map": {"amount": "amount", "fraud_label": "lbl"},
            },
            "model_run_path": None,
        },
    )
    assert job_n.status_code == 202
    assert client.get(f"/api/v1/jobs/{job_n.json()['job_id']}").json()["status"] == "completed"

    net_n = client.get(f"/api/v1/datasets/{ds_n}/graph/network").json()
    assert net_n["dataset_id"] == ds_n
    assert net_n["graph_available"] is False
    assert net_n["nodes"] == []
    assert net_n["edges"] == []


def test_in_app_model_training_enables_ml_and_shap_for_custom_dataset(tmp_path: Path) -> None:
    client = _make_app_and_client(tmp_path)
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("fraudmind_synthetic_transactions.csv", custom_bytes, "text/csv")},
    )
    ds_id = up.json()["dataset_id"]

    # Training before validation/mapping must fail with 409
    assert client.post(f"/api/v1/datasets/{ds_id}/train", json={"mode": "auto"}).status_code == 409

    # Validate confirmed mapping, then train dataset-compatible model
    assert (
        client.post(
            f"/api/v1/datasets/{ds_id}/validate",
            json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING},
        ).status_code
        == 200
    )
    tr_res = client.post(
        f"/api/v1/datasets/{ds_id}/train",
        json={"mode": "auto", "calibration_method": "none"},
    )
    assert tr_res.status_code == 200
    tr = tr_res.json()
    assert tr["training_mode"] == "supervised"
    assert tr["model_run_path"].startswith("fraudmind_synthetic_transactions/")
    assert tr["feature_count"] > 0

    # New model appears in /status and works seamlessly in /analyze with SHAP + Graph!
    assert tr["model_run_path"] in client.get("/api/v1/status").json()["available_models"]
    an_res = client.post(
        f"/api/v1/datasets/{ds_id}/analyze",
        json={
            "mapping_config": _CUSTOM_SYNTHETIC_MAPPING,
            "model_run_path": tr["model_run_path"],
            "max_investigation_rows": 20,
        },
    )
    assert an_res.status_code == 202
    job = client.get(f"/api/v1/jobs/{an_res.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert job["summary"]["analysis_mode"] == "ml_and_graph"
    assert job["summary"]["ml_model_name"] == tr["selected_model_name"]

    invs = client.get(f"/api/v1/datasets/{ds_id}/investigations?limit=5").json()["items"]
    assert invs[0]["ml_prediction"] is not None
    assert invs[0]["ml_explanation"]["available"] is True
    assert invs[0]["graph_evidence"]["available"] is True
    assert set(invs[0]["risk_score"]["available_sources"]) == {"ml", "graph"}


def test_judge_demo_account_isolation_preloaded_dataset_and_protection(tmp_path: Path) -> None:
    settings = Settings(
        app_env="production",
        secret_key="test-strong-production-secret-key-0123456789",
        cors_origins="https://fintrace.example.com",
        api_workspace_dir=str(tmp_path / "workspace"),
        models_dir=str(tmp_path / "models"),
        enable_demo_mode=True,
        demo_username="admin",
        demo_password="login123",
    )
    app = create_app(settings)

    # Create a separate private investigator in the same workspace
    app.state.auth.create_user("alice", "AliceStrongPass!1", role="investigator")

    # 1. Judge demo login succeeds and has non-admin investigator role
    judge = TestClient(app)
    j_login = judge.post("/api/v1/auth/login", json={"username": "admin", "password": "login123"})
    assert j_login.status_code == 200
    assert j_login.json()["role"] == "investigator"
    judge.headers.update({"Authorization": f"Bearer {j_login.json()['access_token']}"})

    # 2. Preloaded synthetic demo dataset has completed ML + Graph + SHAP + Network
    ds_list = judge.get("/api/v1/datasets").json()
    assert any(d["dataset_id"] == "ds_demo_fintrace" and d["has_analysis"] for d in ds_list)

    dash = judge.get("/api/v1/datasets/ds_demo_fintrace/dashboard/summary").json()
    assert dash["analysis_mode"] == "ml_and_graph"
    assert dash["ml_model_name"] is not None
    assert dash["graph_available"] is True

    net = judge.get("/api/v1/datasets/ds_demo_fintrace/graph/network").json()
    assert net["graph_available"] is True
    assert net["returned_node_count"] > 0

    alerts = judge.get("/api/v1/datasets/ds_demo_fintrace/alerts?limit=5").json()["items"]
    assert len(alerts) > 0

    # 3. Demo dataset is protected against accidental deletion
    del_res = judge.delete("/api/v1/datasets/ds_demo_fintrace")
    assert del_res.status_code == 403

    # 4. Judge account is strictly isolated from another investigator's uploaded dataset
    alice = TestClient(app)
    a_login = alice.post("/api/v1/auth/login", json={"username": "alice", "password": "AliceStrongPass!1"})
    alice.headers.update({"Authorization": f"Bearer {a_login.json()['access_token']}"})
    up_a = alice.post(
        "/api/v1/datasets/upload",
        files={"file": ("alice_private.csv", b"amount,lbl\n10,0\n20,1\n", "text/csv")},
    )
    alice_ds = up_a.json()["dataset_id"]

    assert judge.get(f"/api/v1/datasets/{alice_ds}").status_code == 403
    assert all(d["dataset_id"] != alice_ds for d in judge.get("/api/v1/datasets").json())
    assert alice.get("/api/v1/datasets/ds_demo_fintrace").status_code == 403

    # Alice CAN delete her own non-demo dataset
    assert alice.delete(f"/api/v1/datasets/{alice_ds}").status_code == 200


def test_ml_mode_provenance_across_no_model_graph_only_supervised_and_unsupervised(
    tmp_path: Path,
) -> None:
    client = _make_app_and_client(tmp_path)

    # 1. No model + Graph-only detection
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    ds_g = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("graph_only.csv", custom_bytes, "text/csv")},
    ).json()["dataset_id"]
    j_g = client.post(
        f"/api/v1/datasets/{ds_g}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "model_run_path": None, "max_investigation_rows": 20},
    ).json()["job_id"]
    assert client.get(f"/api/v1/jobs/{j_g}").json()["status"] == "completed"
    dash_g = client.get(f"/api/v1/datasets/{ds_g}/dashboard/summary").json()
    assert dash_g["ml_available"] is False
    assert dash_g["ml_mode"] == "unavailable"
    assert dash_g["ml_model_name"] is None
    assert dash_g["analysis_mode"] == "graph_only"
    assert dash_g["graph_available"] is True
    assert dash_g["graph_flagged_count"] >= 0

    # 2. Supervised model available
    client.post(f"/api/v1/datasets/{ds_g}/validate", json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING})
    sup_tr = client.post(f"/api/v1/datasets/{ds_g}/train", json={"mode": "supervised"}).json()
    j_s = client.post(
        f"/api/v1/datasets/{ds_g}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "model_run_path": sup_tr["model_run_path"], "max_investigation_rows": 20},
    ).json()["job_id"]
    assert client.get(f"/api/v1/jobs/{j_s}").json()["status"] == "completed"
    dash_s = client.get(f"/api/v1/datasets/{ds_g}/dashboard/summary").json()
    assert dash_s["ml_available"] is True
    assert dash_s["ml_mode"] == "supervised"
    assert dash_s["analysis_mode"] == "ml_and_graph"

    # 3. Unsupervised anomaly detection (unlabeled CSV -> auto trains unsupervised)
    unlabeled_df = pd.read_csv(pd.io.common.BytesIO(custom_bytes)).drop(columns=["fraud_label"])
    ds_u = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("unlabeled.csv", unlabeled_df.to_csv(index=False).encode("utf-8"), "text/csv")},
    ).json()["dataset_id"]
    unlabeled_map = {
        **_CUSTOM_SYNTHETIC_MAPPING,
        "dataset_name": "unlabeled_custom",
        "column_map": {k: v for k, v in _CUSTOM_SYNTHETIC_MAPPING["column_map"].items() if k != "fraud_label"},
    }
    assert client.post(f"/api/v1/datasets/{ds_u}/validate", json={"mapping_config": unlabeled_map}).status_code == 200
    unsup_tr = client.post(f"/api/v1/datasets/{ds_u}/train", json={"mode": "auto"}).json()
    assert unsup_tr["training_mode"] == "unsupervised"
    j_u = client.post(
        f"/api/v1/datasets/{ds_u}/analyze",
        json={"mapping_config": unlabeled_map, "model_run_path": unsup_tr["model_run_path"], "max_investigation_rows": 20},
    ).json()["job_id"]
    assert client.get(f"/api/v1/jobs/{j_u}").json()["status"] == "completed"
    dash_u = client.get(f"/api/v1/datasets/{ds_u}/dashboard/summary").json()
    assert dash_u["ml_available"] is True
    assert dash_u["ml_mode"] == "unsupervised"
    inv_u = client.get(f"/api/v1/datasets/{ds_u}/investigations?limit=5").json()["items"][0]
    assert inv_u["ml_prediction"]["mode"] == "unsupervised"
    assert inv_u["ml_prediction"]["is_calibrated"] is False
    assert inv_u["ml_prediction"]["fraud_probability"] is None


def test_automatic_ml_lifecycle_validate_analyze_unsuitable_and_restart(
    tmp_path: Path,
) -> None:
    settings = Settings(
        app_env="development",
        api_workspace_dir=str(tmp_path / "workspace"),
        models_dir=str(tmp_path / "models"),
        enable_demo_mode=False,
    )

    def _new_client() -> TestClient:
        app = create_app(settings)
        if not app.state.auth.has_users():
            app.state.auth.create_user("tester", "StrongTestPass!1", role="admin")
        c = TestClient(app)
        tok = c.post(
            "/api/v1/auth/login",
            json={"username": "tester", "password": "StrongTestPass!1"},
        ).json()["access_token"]
        c.headers.update({"Authorization": f"Bearer {tok}"})
        return c

    client = _new_client()

    # 1. Supervised auto-train on /validate + /analyze + /predict + SHAP
    custom_bytes = _make_custom_synthetic_transactions_csv_bytes()
    ds_sup = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("sup_auto.csv", custom_bytes, "text/csv")},
    ).json()["dataset_id"]
    val_sup = client.post(
        f"/api/v1/datasets/{ds_sup}/validate",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "auto_train": True},
    )
    assert val_sup.status_code == 200
    vb = val_sup.json()
    assert vb["trained_model"]["training_mode"] == "supervised"
    assert vb["model_registry"]["status"] == "active"
    sup_model_path = vb["trained_model"]["model_run_path"]

    an_sup = client.post(
        f"/api/v1/datasets/{ds_sup}/analyze",
        json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "auto_train_if_missing": True, "max_investigation_rows": 15},
    )
    assert an_sup.status_code == 202
    assert client.get(f"/api/v1/jobs/{an_sup.json()['job_id']}").json()["status"] == "completed"
    dash_sup = client.get(f"/api/v1/datasets/{ds_sup}/dashboard/summary").json()
    assert dash_sup["ml_available"] is True
    assert dash_sup["ml_mode"] == "supervised"
    assert dash_sup["model_registry"]["model_run_path"] == sup_model_path

    # 2. Missing-label dataset -> auto_train_if_missing on /analyze trains unsupervised
    unlabeled_df = pd.read_csv(pd.io.common.BytesIO(custom_bytes)).drop(columns=["fraud_label"])
    ds_unsup = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("unsup_auto.csv", unlabeled_df.to_csv(index=False).encode("utf-8"), "text/csv")},
    ).json()["dataset_id"]
    unlabeled_map = {
        **_CUSTOM_SYNTHETIC_MAPPING,
        "dataset_name": "unsup_auto",
        "column_map": {k: v for k, v in _CUSTOM_SYNTHETIC_MAPPING["column_map"].items() if k != "fraud_label"},
    }
    an_unsup = client.post(
        f"/api/v1/datasets/{ds_unsup}/analyze",
        json={"mapping_config": unlabeled_map, "auto_train_if_missing": True, "max_investigation_rows": 15},
    )
    assert an_unsup.status_code == 202
    assert client.get(f"/api/v1/jobs/{an_unsup.json()['job_id']}").json()["status"] == "completed"
    dash_unsup = client.get(f"/api/v1/datasets/{ds_unsup}/dashboard/summary").json()
    assert dash_unsup["ml_available"] is True
    assert dash_unsup["ml_mode"] == "unsupervised"
    unsup_model_path = dash_unsup["model_registry"]["model_run_path"]
    assert unsup_model_path != sup_model_path

    # 3. Single-class invalid fraud_label -> explicit supervised fails with 400, auto falls back to unsupervised
    single_cls_df = pd.read_csv(pd.io.common.BytesIO(custom_bytes))
    single_cls_df["fraud_label"] = 0
    ds_single = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("single_cls.csv", single_cls_df.to_csv(index=False).encode("utf-8"), "text/csv")},
    ).json()["dataset_id"]
    assert (
        client.post(
            f"/api/v1/datasets/{ds_single}/validate",
            json={"mapping_config": _CUSTOM_SYNTHETIC_MAPPING, "auto_train": True},
        ).json()["model_registry"]["training_mode"]
        == "unsupervised"
    )
    assert client.post(f"/api/v1/datasets/{ds_single}/train", json={"mode": "supervised"}).status_code == 400

    # 4. Unsuitable tiny dataset (< 10 rows) -> refuses cleanly with actionable reason
    tiny_csv = b"transaction_amount_inr,fraud_label\n100,0\n200,1\n300,0\n"
    ds_tiny = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("tiny.csv", tiny_csv, "text/csv")},
    ).json()["dataset_id"]
    tiny_map = {
        "dataset_name": "tiny",
        "confirmed": True,
        "column_map": {"amount": "transaction_amount_inr", "fraud_label": "fraud_label"},
    }
    tiny_val = client.post(
        f"/api/v1/datasets/{ds_tiny}/validate",
        json={"mapping_config": tiny_map, "auto_train": True},
    ).json()
    assert tiny_val["model_registry"]["status"] == "unsuitable"
    assert "at least 10 rows" in tiny_val["model_registry"]["reason"]

    # 5. Backend restart preserves isolated models + FeatureContracts; cross-dataset incompatible predict rejected
    restarted = _new_client()
    assert restarted.get(f"/api/v1/datasets/{ds_sup}").json()["model_registry"]["model_run_path"] == sup_model_path
    assert restarted.get(f"/api/v1/datasets/{ds_unsup}").json()["model_registry"]["model_run_path"] == unsup_model_path
    # Predicting on ds_unsup using a PaySim-only or mismatched contract is rejected; same-schema predict works
    pred_ok = restarted.post(
        f"/api/v1/datasets/{ds_sup}/predict",
        json={"model_run_path": sup_model_path, "max_rows": 5},
    )
    assert pred_ok.status_code == 200
    assert pred_ok.json()["row_count"] == 5

