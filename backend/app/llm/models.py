"""LLM role definitions and model mappings."""

from enum import Enum

from app.llm.config import settings


class LLMRole(Enum):
    """Agent roles in the system, each mapped to a specific GLM model."""

    ORCHESTRATOR = "orchestrator"
    WORKER = "worker"
    REVIEWER = "reviewer"
    WRITER = "writer"


# Map roles to settings attribute names
_ROLE_MODEL_ATTR: dict[LLMRole, str] = {
    LLMRole.ORCHESTRATOR: "GLM_MODEL_ORCHESTRATOR",
    LLMRole.WORKER: "GLM_MODEL_WORKER",
    LLMRole.REVIEWER: "GLM_MODEL_REVIEWER",
    LLMRole.WRITER: "GLM_MODEL_WRITER",
}

# Temperature presets per role
_ROLE_TEMPERATURE: dict[LLMRole, float] = {
    LLMRole.ORCHESTRATOR: 0.1,
    LLMRole.WORKER: 0.3,
    LLMRole.REVIEWER: 0.1,
    LLMRole.WRITER: 0.7,
}


def _resolve_role(role: "LLMRole | str") -> LLMRole:
    """Normalize string or enum to LLMRole enum."""
    if isinstance(role, LLMRole):
        return role
    return LLMRole(role)


def get_model_for_role(role: "LLMRole | str") -> str:
    """Return the configured model name for a given role."""
    resolved = _resolve_role(role)
    attr = _ROLE_MODEL_ATTR[resolved]
    return getattr(settings, attr)


def get_temperature_for_role(role: "LLMRole | str") -> float:
    """Return the temperature preset for a given role."""
    resolved = _resolve_role(role)
    return _ROLE_TEMPERATURE[resolved]
