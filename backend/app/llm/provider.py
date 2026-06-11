"""LLM provider: factory for creating pre-configured ChatOpenAI instances."""

from langchain_openai import ChatOpenAI

from app.llm.config import settings
from app.llm.models import (
    LLMRole,
    get_model_for_role,
    get_temperature_for_role,
    _resolve_role,
)


def get_llm(role: "LLMRole | str") -> ChatOpenAI:
    """Create a ChatOpenAI instance pre-configured for the given agent role.

    Args:
        role: One of 'orchestrator', 'worker', 'reviewer', 'writer'
              or an LLMRole enum member.

    Returns:
        A ChatOpenAI instance configured with the appropriate model,
        temperature, base_url, and api_key for the role.

    Raises:
        ValueError: If the role is not recognized.
    """
    try:
        resolved = _resolve_role(role)
    except ValueError:
        raise ValueError(f"Unknown role: {role!r}") from None

    return ChatOpenAI(
        base_url=settings.GLM_BASE_URL,
        api_key=settings.GLM_API_KEY,
        model=get_model_for_role(resolved),
        temperature=get_temperature_for_role(resolved),
    )
