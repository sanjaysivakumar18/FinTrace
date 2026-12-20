"""FraudMind Phase 8 Private Local AI Investigation Assistant."""

from app.ai_assistant.assistant_service import LocalInvestigationAssistant
from app.ai_assistant.models import AssistantAnswer, AssistantStatus, EvidenceReference
from app.ai_assistant.ollama_client import OllamaLocalClient
from app.ai_assistant.safety import detect_unsafe_query, sanitize_user_query

__all__ = [
    "AssistantAnswer",
    "AssistantStatus",
    "EvidenceReference",
    "LocalInvestigationAssistant",
    "OllamaLocalClient",
    "detect_unsafe_query",
    "sanitize_user_query",
]
