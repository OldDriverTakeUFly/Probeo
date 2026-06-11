"""Integration tests for the LLM layer - requires real GLM API key.

Run with: pytest tests/test_llm/test_integration.py -v --run-integration

These tests make real API calls to the GLM (ZhipuAI) endpoint and require:
  - GLM_API_KEY environment variable to be set.
"""

import os

import pytest
from pydantic import BaseModel


class GreetingResult(BaseModel):
    greeting: str
    language: str


@pytest.mark.integration
class TestRealGLMCall:
    """Integration tests that call the real GLM API."""

    @pytest.fixture(autouse=True)
    def check_api_key(self):
        if not os.environ.get("GLM_API_KEY"):
            pytest.skip("GLM_API_KEY not set")

    def test_basic_completion(self):
        """Worker model returns a non-empty response."""
        from app.llm.provider import get_llm

        llm = get_llm("worker")
        response = llm.invoke("Say 'hello' and nothing else.")
        assert response.content
        assert len(response.content.strip()) > 0

    def test_structured_output_validation(self):
        """Orchestrator model returns parseable JSON that validates."""
        from app.llm.provider import get_llm
        from app.llm.validation import validate_llm_output

        llm = get_llm("orchestrator")
        response = llm.invoke(
            'Return a JSON object with fields "greeting" (a greeting string) '
            'and "language" (the language name). Return ONLY the JSON, no other text.'
        )
        result = validate_llm_output(response.content, GreetingResult)
        assert isinstance(result, GreetingResult)
        assert result.greeting
        assert result.language

    def test_tool_call_with_retry(self):
        """Model calls a tool when tools are provided."""
        from app.llm.provider import get_llm
        from app.llm.validation import invoke_with_tool_retry

        llm = get_llm("worker")

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                },
            }
        ]

        response = invoke_with_tool_retry(
            llm,
            messages=[{"role": "user", "content": "What's the weather in Beijing?"}],
            tools=tools,
            max_retries=2,
        )
        assert response.tool_calls
        assert len(response.tool_calls) > 0
        assert response.tool_calls[0]["name"] == "get_weather"
