"""Deterministic synthetic demo dataset & pre-analyzed workspace seeding for FinTrace."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.data_processing.dataset_loader import compute_sha256
from app.data_processing.schema_inspector import inspect_dataset_schema

DEMO_DATASET_ID = "ds_demo_fintrace"

DEMO_MAPPING_CONFIG: dict[str, Any] = {
    "dataset_name": "fintrace_demo_transactions",
    "confirmed": True,
    "description": "Preloaded synthetic INR transaction dataset for FinTrace hackathon evaluation.",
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


def generate_demo_transactions_csv_bytes(row_count: int = 120) -> bytes:
    """Generate deterministic synthetic INR transaction rows with realistic fraud & graph patterns."""
    channels = ["TRANSFER", "WITHDRAWAL", "PAYMENT", "PURCHASE"]
    segments = ["Electronics", "Utilities", "Travel", "Groceries", "Retail"]
    cities = ["Chennai", "Mumbai", "Bengaluru", "Coimbatore", "Hyderabad"]
    fraud_indices = {8, 22, 39, 54, 71, 88, 102, 114}

    rows: list[dict[str, Any]] = []
    for i in range(row_count):
        is_fraud = 1 if i in fraud_indices else 0
        if i % 6 == 0 or is_fraud:
            src = "ACC1000" if i % 2 == 0 else "ACC1042"
            dst = "ACC2001" if i % 3 == 0 else f"ACC{2002 + (i % 10)}"
        else:
            src = f"ACC{1001 + (i % 22)}"
            dst = f"ACC{2002 + ((i * 3) % 24)}"

        amt = round(68500.0 + (i * 215.5) if is_fraud else 320.0 + ((i * 197) % 14500) + 0.45, 2)
        day = 1 + (i // 24)
        hour = (8 + i) % 24
        minute = (i * 17) % 60
        rows.append(
            {
                "transaction_ref": f"TXN{i + 1:05d}",
                "transaction_time": f"2026-12-{day:02d} {hour:02d}:{minute:02d}:00",
                "source_account": src,
                "destination_account": dst,
                "transaction_amount_inr": amt,
                "payment_channel": "TRANSFER" if is_fraud else channels[i % len(channels)],
                "merchant_segment": "Electronics" if is_fraud else segments[i % len(segments)],
                "device_reference": f"DEV{(i % 16) + 1:03d}",
                "city": cities[i % len(cities)],
                "fraud_label": is_fraud,
            }
        )

    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def seed_demo_dataset_if_missing(workspace: Any, *, owner_username: str) -> None:
    """Idempotently seed, train, and analyze the protected synthetic demo dataset."""
    ds_dir = Path(workspace.datasets_dir) / DEMO_DATASET_ID
    if (ds_dir / "analysis_summary.json").is_file():
        return

    ds_dir.mkdir(parents=True, exist_ok=True)
    raw_path = ds_dir / "raw.csv"
    if not raw_path.is_file():
        raw_path.write_bytes(generate_demo_transactions_csv_bytes())

    sample_df = pd.read_csv(raw_path, nrows=5000)
    inspection = inspect_dataset_schema(
        sample_df, dataset_name="fintrace_demo_transactions.csv"
    ).to_dict()
    meta = {
        "dataset_id": DEMO_DATASET_ID,
        "original_filename": "fintrace_demo_transactions.csv",
        "stored_filename": "raw.csv",
        "stored_format": "csv",
        "size_bytes": int(raw_path.stat().st_size),
        "sha256": compute_sha256(raw_path),
        "owner_username": owner_username,
        "is_demo_dataset": True,
        "protected": True,
        "created_at_utc": "2026-12-20T00:00:00+00:00",
        "inspection_report": inspection,
    }
    (ds_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    workspace.validate_dataset(
        DEMO_DATASET_ID,
        mapping_config=DEMO_MAPPING_CONFIG,
    )
    train_res = workspace.train_dataset_model(
        DEMO_DATASET_ID,
        mode="auto",
        calibration_method="none",
    )
    created = workspace.create_analysis_job(
        DEMO_DATASET_ID,
        mapping_config=DEMO_MAPPING_CONFIG,
        model_run_path=train_res["model_run_path"],
        max_investigation_rows=40,
        max_graph_nodes=20_000,
    )
    workspace.execute_analysis_job(
        created["job"]["job_id"],
        DEMO_DATASET_ID,
        created["params"],
    )

