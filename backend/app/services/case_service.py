"""Dataset- and owner-isolated investigation case management with audit history."""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

from fastapi import HTTPException, status

_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _validate_safe_id(value: str, label: str = "id") -> str:
    if not value or not _SAFE_ID_RE.match(value):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label}: contains disallowed characters.",
        )
    return value

CaseStatus = Literal[
    "Open",
    "Under Review",
    "Confirmed Fraud",
    "False Positive",
    "Closed",
]

VALID_CASE_STATUSES: Final[frozenset[str]] = frozenset(
    {"Open", "Under Review", "Confirmed Fraud", "False Positive", "Closed"}
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CaseService:
    """File-backed case management isolated per dataset and authenticated owner."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.cases_dir = Path(workspace_root).resolve() / "cases"
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _case_path(self, case_id: str) -> Path:
        safe_id = _validate_safe_id(case_id, "case_id")
        target = (self.cases_dir / f"{safe_id}.json").resolve()
        if not target.is_relative_to(self.cases_dir):
            raise HTTPException(status_code=400, detail="Invalid case_id.")
        return target

    def _read_case(self, case_id: str) -> dict[str, Any]:
        path = self._case_path(case_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_case(self, case_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._case_path(case_id).write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )

    def _assert_case_access(
        self, case_data: dict[str, Any], dataset_id: str, username: str, role: str
    ) -> None:
        if case_data.get("dataset_id") != dataset_id:
            raise HTTPException(
                status_code=404,
                detail=f"Case '{case_data.get('case_id')}' not found for dataset '{dataset_id}'.",
            )
        if role != "admin" and case_data.get("owner_username") != username:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this case.",
            )

    def list_cases(
        self, dataset_id: str, *, username: str, role: str
    ) -> list[dict[str, Any]]:
        _validate_safe_id(dataset_id, "dataset_id")
        items: list[dict[str, Any]] = []
        with self._lock:
            files = sorted(self.cases_dir.glob("*.json"))
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if data.get("dataset_id") != dataset_id:
                continue
            if role != "admin" and data.get("owner_username") != username:
                continue
            items.append(data)
        items.sort(key=lambda c: c.get("updated_at_utc", ""), reverse=True)
        return items

    def get_case(
        self, dataset_id: str, case_id: str, *, username: str, role: str
    ) -> dict[str, Any]:
        data = self._read_case(case_id)
        self._assert_case_access(data, dataset_id, username, role)
        return data

    def create_case(
        self,
        dataset_id: str,
        *,
        owner_username: str,
        title: str,
        transaction_refs: list[str] | None = None,
        account_ids: list[str] | None = None,
        evidence_refs: list[str] | None = None,
        initial_note: str | None = None,
        case_status: str = "Open",
    ) -> dict[str, Any]:
        _validate_safe_id(dataset_id, "dataset_id")
        clean_title = title.strip()
        if not clean_title:
            raise HTTPException(status_code=400, detail="Case title cannot be empty.")
        if case_status not in VALID_CASE_STATUSES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid case status '{case_status}'. Allowed: {sorted(VALID_CASE_STATUSES)}.",
            )

        now = _utc_now()
        case_id = f"case_{uuid.uuid4().hex[:10]}"
        notes: list[dict[str, Any]] = []
        if initial_note and initial_note.strip():
            notes.append(
                {
                    "note_id": f"note_{uuid.uuid4().hex[:8]}",
                    "author": owner_username,
                    "created_at_utc": now,
                    "text": initial_note.strip(),
                }
            )

        case_payload: dict[str, Any] = {
            "case_id": case_id,
            "dataset_id": dataset_id,
            "owner_username": owner_username,
            "title": clean_title,
            "status": case_status,
            "transaction_refs": sorted({t.strip() for t in (transaction_refs or []) if t.strip()}),
            "account_ids": sorted({a.strip() for a in (account_ids or []) if a.strip()}),
            "evidence_refs": sorted({e.strip() for e in (evidence_refs or []) if e.strip()}),
            "notes": notes,
            "created_at_utc": now,
            "updated_at_utc": now,
            "history": [
                {
                    "timestamp_utc": now,
                    "actor": owner_username,
                    "action": "case_created",
                    "detail": f"Created case '{clean_title}' with status '{case_status}'.",
                }
            ],
        }
        self._write_case(case_id, case_payload)
        return case_payload

    def update_case(
        self,
        dataset_id: str,
        case_id: str,
        *,
        actor_username: str,
        actor_role: str,
        case_status: str | None = None,
        add_transaction_refs: list[str] | None = None,
        add_account_ids: list[str] | None = None,
        add_evidence_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        data = self.get_case(dataset_id, case_id, username=actor_username, role=actor_role)
        now = _utc_now()
        changes: list[str] = []

        if case_status is not None:
            if case_status not in VALID_CASE_STATUSES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid status '{case_status}'. Allowed: {sorted(VALID_CASE_STATUSES)}.",
                )
            if case_status != data["status"]:
                old_status = data["status"]
                data["status"] = case_status
                changes.append(f"Status changed: {old_status} -> {case_status}")

        for field_name, incoming in (
            ("transaction_refs", add_transaction_refs),
            ("account_ids", add_account_ids),
            ("evidence_refs", add_evidence_refs),
        ):
            if incoming:
                existing = set(data.get(field_name) or [])
                added = sorted({x.strip() for x in incoming if x.strip()} - existing)
                if added:
                    data[field_name] = sorted(existing | set(added))
                    changes.append(f"Linked {field_name}: {', '.join(added)}")

        if changes:
            data["updated_at_utc"] = now
            data.setdefault("history", []).append(
                {
                    "timestamp_utc": now,
                    "actor": actor_username,
                    "action": "case_updated",
                    "detail": "; ".join(changes),
                }
            )
            self._write_case(case_id, data)
        return data

    def add_note(
        self,
        dataset_id: str,
        case_id: str,
        *,
        actor_username: str,
        actor_role: str,
        text: str,
    ) -> dict[str, Any]:
        clean = text.strip()
        if not clean:
            raise HTTPException(status_code=400, detail="Note text cannot be empty.")
        data = self.get_case(dataset_id, case_id, username=actor_username, role=actor_role)
        now = _utc_now()
        data.setdefault("notes", []).append(
            {
                "note_id": f"note_{uuid.uuid4().hex[:8]}",
                "author": actor_username,
                "created_at_utc": now,
                "text": clean,
            }
        )
        data["updated_at_utc"] = now
        data.setdefault("history", []).append(
            {
                "timestamp_utc": now,
                "actor": actor_username,
                "action": "note_added",
                "detail": clean[:160],
            }
        )
        self._write_case(case_id, data)
        return data
