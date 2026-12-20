"""Loopback-only HTTP client for local Ollama inference (stdlib urllib, zero extra deps)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

from app.ai_assistant.models import AssistantStatus

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_RECOMMENDED_MODEL = "llama3.2:3b"


def _assert_loopback(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            "Refusing non-loopback Ollama URL. Financial transaction data may only be "
            "processed by a local loopback Ollama instance."
        )
    return base_url.rstrip("/")


class OllamaLocalClient:
    """Strictly loopback-only client for local Ollama /api/tags and /api/chat."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        configured_model: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = _assert_loopback(base_url)
        self.configured_model = configured_model.strip()
        self.timeout_seconds = timeout_seconds

    def get_status(self) -> AssistantStatus:
        """Probe local Ollama daemon for reachability and installed models."""
        tags_url = f"{self.base_url}/api/tags"
        req = urllib.request.Request(tags_url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [
                str(m.get("name"))
                for m in data.get("models", [])
                if m.get("name")
            ]
            return AssistantStatus(
                ollama_available=True,
                ollama_base_url=self.base_url,
                configured_model=self.configured_model or (models[0] if models else ""),
                installed_models=models,
                recommended_model=DEFAULT_RECOMMENDED_MODEL,
            )
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return AssistantStatus(
                ollama_available=False,
                ollama_base_url=self.base_url,
                configured_model=self.configured_model,
                installed_models=[],
                recommended_model=DEFAULT_RECOMMENDED_MODEL,
            )

    def resolve_model(self, status: AssistantStatus) -> str | None:
        """Return configured model if available, or first installed local model."""
        if not status.ollama_available:
            return None
        if self.configured_model:
            if (
                self.configured_model in status.installed_models
                or any(m.startswith(f"{self.configured_model}:") for m in status.installed_models)
            ):
                return self.configured_model
            return None
        return status.installed_models[0] if status.installed_models else None

    def chat(self, model: str, system_prompt: str, user_prompt: str) -> str:
        """Call local Ollama /api/chat (stream=false) strictly on loopback."""
        payload = json.dumps(
            {
                "model": model,
                "stream": False,
                "options": {"temperature": 0.1},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        message = body.get("message") or {}
        content = str(message.get("content", "")).strip()
        if not content:
            raise RuntimeError("Local Ollama returned an empty response.")
        return content

