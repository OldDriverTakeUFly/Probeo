"""Tests for app/llm/validation.py."""

import json
from typing import Optional
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel


class SampleOutput(BaseModel):
    """Sample Pydantic model for testing."""

    name: str
    score: float
    tags: list[str] = []


class TestValidateLLMOutput:
    """Test validate_llm_output function."""

    def test_valid_plain_json(self):
        """Validates clean JSON string."""
        from app.llm.validation import validate_llm_output

        raw = '{"name": "test", "score": 9.5, "tags": ["a", "b"]}'
        result = validate_llm_output(raw, SampleOutput)
        assert isinstance(result, SampleOutput)
        assert result.name == "test"
        assert result.score == 9.5
        assert result.tags == ["a", "b"]

    def test_json_in_markdown_code_block(self):
        """Strips ```json...``` wrapper and validates."""
        from app.llm.validation import validate_llm_output

        raw = '```json\n{"name": "wrapped", "score": 7.0}\n```'
        result = validate_llm_output(raw, SampleOutput)
        assert isinstance(result, SampleOutput)
        assert result.name == "wrapped"
        assert result.score == 7.0

    def test_json_in_plain_code_block(self):
        """Strips ```...``` wrapper without language tag."""
        from app.llm.validation import validate_llm_output

        raw = '```\n{"name": "plain", "score": 3.0}\n```'
        result = validate_llm_output(raw, SampleOutput)
        assert result.name == "plain"

    def test_json_with_leading_trailing_whitespace(self):
        """Handles whitespace around JSON."""
        from app.llm.validation import validate_llm_output

        raw = '\n  {"name": "spaced", "score": 1.0}  \n'
        result = validate_llm_output(raw, SampleOutput)
        assert result.name == "spaced"

    def test_invalid_json_raises(self):
        """Raises ValueError for non-JSON string."""
        from app.llm.validation import validate_llm_output

        with pytest.raises(ValueError):
            validate_llm_output("not json at all", SampleOutput)

    def test_invalid_schema_raises(self):
        """Raises ValueError for JSON that doesn't match schema."""
        from app.llm.validation import validate_llm_output

        raw = '{"wrong_field": true}'
        with pytest.raises(ValueError):
            validate_llm_output(raw, SampleOutput)

    def test_defaults_applied(self):
        """Pydantic defaults are applied for optional fields."""
        from app.llm.validation import validate_llm_output

        raw = '{"name": "minimal", "score": 5.0}'
        result = validate_llm_output(raw, SampleOutput)
        assert result.tags == []

    def test_extra_fields_stripped(self):
        """Extra fields in JSON don't cause errors (model is strict=False)."""
        from app.llm.validation import validate_llm_output

        raw = '{"name": "extra", "score": 2.0, "unknown": "field"}'
        result = validate_llm_output(raw, SampleOutput)
        assert result.name == "extra"


class TestInvokeWithToolRetry:
    """Test invoke_with_tool_retry function."""

    def test_successful_tool_call_first_try(self):
        """Returns response immediately when tool is called."""
        from app.llm.validation import invoke_with_tool_retry

        llm = MagicMock()
        mock_response = MagicMock()
        mock_response.tool_calls = [{"name": "some_tool", "args": {}}]
        llm.invoke.return_value = mock_response

        # Bind tools to get bound_llm
        mock_bound = MagicMock()
        mock_bound.invoke.return_value = mock_response
        llm.bind_tools.return_value = mock_bound

        result = invoke_with_tool_retry(
            llm, [], tools=[{"type": "function", "function": {"name": "some_tool"}}]
        )
        assert result == mock_response

    def test_retries_when_no_tool_call(self):
        """Retries up to max_retries when model doesn't call tool."""
        from app.llm.validation import invoke_with_tool_retry

        llm = MagicMock()
        no_tool_response = MagicMock()
        no_tool_response.tool_calls = []
        no_tool_response.content = "I'll help you with that."

        good_response = MagicMock()
        good_response.tool_calls = [{"name": "some_tool", "args": {}}]

        mock_bound = MagicMock()
        mock_bound.invoke.side_effect = [no_tool_response, good_response]
        llm.bind_tools.return_value = mock_bound

        result = invoke_with_tool_retry(
            llm,
            [],
            tools=[{"type": "function", "function": {"name": "some_tool"}}],
            max_retries=2,
        )
        assert result == good_response
        assert mock_bound.invoke.call_count == 2

    def test_raises_after_max_retries(self):
        """Raises RuntimeError after exhausting retries."""
        from app.llm.validation import invoke_with_tool_retry

        llm = MagicMock()
        no_tool_response = MagicMock()
        no_tool_response.tool_calls = []
        no_tool_response.content = "text response"

        mock_bound = MagicMock()
        mock_bound.invoke.return_value = no_tool_response
        llm.bind_tools.return_value = mock_bound

        with pytest.raises(RuntimeError, match="tool"):
            invoke_with_tool_retry(
                llm,
                [],
                tools=[{"type": "function", "function": {"name": "some_tool"}}],
                max_retries=2,
            )

    def test_retry_count_correct(self):
        """With max_retries=2, total attempts = 3 (1 initial + 2 retries)."""
        from app.llm.validation import invoke_with_tool_retry

        llm = MagicMock()
        no_tool_response = MagicMock()
        no_tool_response.tool_calls = []
        no_tool_response.content = "text"

        mock_bound = MagicMock()
        mock_bound.invoke.return_value = no_tool_response
        llm.bind_tools.return_value = mock_bound

        with pytest.raises(RuntimeError):
            invoke_with_tool_retry(
                llm,
                [],
                tools=[{"type": "function", "function": {"name": "some_tool"}}],
                max_retries=2,
            )
        # 1 initial + 2 retries = 3 total
        assert mock_bound.invoke.call_count == 3
