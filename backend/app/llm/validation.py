"""LLM output validation and retry utilities."""

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# Regex to strip markdown code blocks
_CODE_BLOCK_RE = re.compile(r"```(?:\w+)?\s*\n?(.*?)```", re.DOTALL)


def validate_llm_output(output: str, schema: type[T]) -> T:
    """Parse JSON from LLM output and validate against a Pydantic model.

    Handles LLM output that may be wrapped in markdown code blocks
    (```json ... ``` or ``` ... ```).

    Args:
        output: Raw LLM output string, possibly wrapped in code blocks.
        schema: Pydantic model class to validate against.

    Returns:
        Validated Pydantic model instance.

    Raises:
        ValueError: If the output cannot be parsed as JSON or fails validation.
    """
    text = output.strip()

    # Strip markdown code block wrapper if present
    match = _CODE_BLOCK_RE.search(text)
    if match:
        text = match.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON from LLM output: {e}") from e

    try:
        return schema.model_validate(data)
    except ValidationError as e:
        raise ValueError(f"LLM output failed schema validation: {e}") from e


def invoke_with_tool_retry(
    llm,
    messages: list,
    tools: list,
    max_retries: int = 2,
) -> object:
    """Invoke LLM with tools, retrying if the model doesn't call a tool.

    GLM's tool_choice only supports 'auto', so the model might return
    a plain text response instead of calling a tool. This function retries
    up to max_retries times when that happens.

    Args:
        llm: A ChatOpenAI instance.
        messages: List of message dicts/BaseMessages.
        tools: List of tool definitions to bind.
        max_retries: Maximum number of retries after the initial attempt.

    Returns:
        The LLM response with at least one tool_call.

    Raises:
        RuntimeError: If all attempts are exhausted without a tool call.
    """
    bound_llm = llm.bind_tools(tools)

    attempts = 1 + max_retries
    response = None
    for _ in range(attempts):
        response = bound_llm.invoke(messages)
        if response.tool_calls:
            return response

    last_content = repr(response.content) if response is not None else "N/A"
    raise RuntimeError(
        f"Model did not call any tool after {attempts} attempts. "
        f"Last response content: {last_content}"
    )
