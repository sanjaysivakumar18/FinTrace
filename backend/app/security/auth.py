"""Local authentication, password hashing (scrypt), and session management.

Uses Python standard library only (zero external auth dependencies).
No passwords or secrets are ever hardcoded; user accounts live in git-ignored
``data/api_workspace/users.json`` with per-user salted scrypt hashes.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import HTTPException, status

UserRole = Literal["admin", "investigator"]


@dataclass
class AuthUser:
    """Authenticated user context (never contains password or hash)."""

    username: str
    role: UserRole


def hash_password(password: str, *, salt_hex: str | None = None) -> str:
    """Return ``scrypt$<salt_hex>$<derived_hex>`` using a random 16-byte salt."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32
    )
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a stored scrypt hash."""
    try:
        scheme, salt_hex, expected_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        candidate = hash_password(password, salt_hex=salt_hex)
        return hmac.compare_digest(candidate, stored_hash)
    except Exception:
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthService:
    """File-backed user & session store inside the git-ignored workspace directory."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        session_ttl_minutes: int = 480,
        auth_enabled: bool = True,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.users_path = self.workspace_dir / "users.json"
        self.sessions_path = self.workspace_dir / "sessions.json"
        self.session_ttl_seconds = max(60, int(session_ttl_minutes) * 60)
        self.auth_enabled = auth_enabled
        self._lock = threading.Lock()

    def _read_json(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _write_json(self, path: Path, data: dict[str, Any]) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)

    def has_users(self) -> bool:
        with self._lock:
            return bool(self._read_json(self.users_path))

    def create_user(
        self,
        username: str,
        password: str,
        *,
        role: UserRole = "investigator",
        is_demo: bool = False,
    ) -> AuthUser:
        uname = username.strip().lower()
        if not uname or len(uname) < 3 or not all(c.isalnum() or c in "_-." for c in uname):
            raise ValueError("Username must be >=3 chars using letters, digits, _, -, or .")
        if role not in {"admin", "investigator"}:
            raise ValueError("Role must be 'admin' or 'investigator'.")
        pw_hash = hash_password(password)
        with self._lock:
            users = self._read_json(self.users_path)
            users[uname] = {
                "password_hash": pw_hash,
                "role": role,
                "is_demo": bool(is_demo),
            }
            self._write_json(self.users_path, users)
        return AuthUser(username=uname, role=role)

    def ensure_demo_user(self, username: str, password: str) -> AuthUser | None:
        """Safely provision a dedicated non-admin demo account if not occupied by a real admin."""
        uname = username.strip().lower()
        if not uname or not password:
            return None
        with self._lock:
            users = self._read_json(self.users_path)
            existing = users.get(uname)
            if existing is not None and existing.get("role") == "admin" and not existing.get("is_demo"):
                # Never overwrite a real production administrator account.
                return None
            if existing is not None and existing.get("is_demo"):
                if verify_password(password, str(existing.get("password_hash", ""))):
                    return AuthUser(username=uname, role="investigator")
            pw_hash = hash_password(password)
            users[uname] = {
                "password_hash": pw_hash,
                "role": "investigator",
                "is_demo": True,
            }
            self._write_json(self.users_path, users)
        return AuthUser(username=uname, role="investigator")

    def authenticate(self, username: str, password: str) -> tuple[str, AuthUser, int]:
        uname = username.strip().lower()
        with self._lock:
            users = self._read_json(self.users_path)
            record = users.get(uname)
        if not record or not verify_password(password, str(record.get("password_hash", ""))):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
            )
        role: UserRole = "admin" if record.get("role") == "admin" else "investigator"
        token = secrets.token_urlsafe(32)
        expires_at = int(time.time()) + self.session_ttl_seconds
        token_hash = _hash_token(token)
        with self._lock:
            sessions = self._read_json(self.sessions_path)
            # Prune expired sessions lazily.
            now = int(time.time())
            sessions = {k: v for k, v in sessions.items() if int(v.get("expires_at", 0)) > now}
            sessions[token_hash] = {
                "username": uname,
                "role": role,
                "expires_at": expires_at,
            }
            self._write_json(self.sessions_path, sessions)
        return token, AuthUser(username=uname, role=role), expires_at

    def verify_token(self, token: str | None) -> AuthUser:
        if not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        token_hash = _hash_token(token)
        now = int(time.time())
        with self._lock:
            sessions = self._read_json(self.sessions_path)
            sess = sessions.get(token_hash)
            if not sess or int(sess.get("expires_at", 0)) <= now:
                if sess:
                    sessions.pop(token_hash, None)
                    self._write_json(self.sessions_path, sessions)
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or expired session token.",
                )
        role: UserRole = "admin" if sess.get("role") == "admin" else "investigator"
        return AuthUser(username=str(sess["username"]), role=role)

    def revoke_token(self, token: str | None) -> None:
        if not token:
            return
        token_hash = _hash_token(token)
        with self._lock:
            sessions = self._read_json(self.sessions_path)
            if token_hash in sessions:
                sessions.pop(token_hash, None)
                self._write_json(self.sessions_path, sessions)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Manage local FraudMind API users (stored hashed under data/api_workspace/)."
    )
    parser.add_argument("--workspace-dir", type=str, required=True)
    parser.add_argument("--create-user", type=str, required=True)
    parser.add_argument("--role", choices=("admin", "investigator"), default="admin")
    parser.add_argument("--password", type=str, default=None, help="Optional; otherwise prompted securely.")
    args = parser.parse_args(argv)

    password = args.password if args.password is not None else getpass.getpass("Password (min 8 chars): ")
    svc = AuthService(args.workspace_dir)
    user = svc.create_user(args.create_user, password, role=args.role)
    print(f"Created/updated local user '{user.username}' with role '{user.role}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

