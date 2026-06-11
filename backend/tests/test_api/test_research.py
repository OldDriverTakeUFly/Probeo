"""Tests for research API routes — wired to real pipeline with mocked LLM."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from httpx import AsyncClient


def _make_mock_llm() -> MagicMock:
    """Build a mock LLM returning valid canned responses for all agent roles."""

    def _invoke(messages, **kwargs):
        resp = MagicMock()
        tools = kwargs.get("tools", [])
        content_str = ""
        if isinstance(messages, list):
            for m in messages:
                c = m if isinstance(m, dict) else {"content": getattr(m, "content", "")}
                content_str += c.get("content", "") if isinstance(c, dict) else ""

        if tools:
            resp.content = "Mock search result with some findings about the topic."
        elif "评审" in content_str or "质量" in content_str:
            resp.content = '{"confidence": 0.8, "citation_accuracy": 0.8, "completeness": 0.8, "consistency": 0.8, "feedback": "ok", "gaps_found": []}'
        elif "分解" in content_str or "子任务" in content_str:
            resp.content = '{"sub_tasks": [{"focus_area": "test area", "search_queries": ["test query"], "priority": 3}]}'
        elif "撰写" in content_str or "报告" in content_str:
            resp.content = "# Mock Research Report\n\n## 摘要\n\nThis is a test report."
        elif "搜索" in content_str or "总结" in content_str:
            resp.content = "Mock search result."
        else:
            resp.content = '{"sub_tasks": [{"focus_area": "test area", "search_queries": ["test query"], "priority": 3}]}'
        resp.usage_metadata = {"total_tokens": 100}
        return resp

    llm = MagicMock()
    llm.invoke = _invoke
    return llm


@pytest.fixture(autouse=True)
def _mock_llm():
    mock = _make_mock_llm()
    with (
        patch("app.agents.orchestrator.get_llm", return_value=mock),
        patch("app.agents.researcher.get_llm", return_value=mock),
        patch("app.agents.reviewer.get_llm", return_value=mock),
        patch("app.agents.writer.get_llm", return_value=mock),
    ):
        yield mock


@pytest.fixture(autouse=True)
def _reset_pipeline():
    from app.agents.pipeline import pipeline

    pipeline._sessions.clear()
    pipeline._queues.clear()
    yield
    pipeline._sessions.clear()
    pipeline._queues.clear()


@pytest.mark.anyio
async def test_create_research_valid_query(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/research", json={"query": "What is quantum computing?"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "session_id" in data
    assert data["status"] == "started"
    assert isinstance(data["session_id"], str)


@pytest.mark.anyio
async def test_create_research_empty_body(client: AsyncClient) -> None:
    resp = await client.post("/api/research", json={})
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_create_research_short_query(client: AsyncClient) -> None:
    resp = await client.post("/api/research", json={"query": "short"})
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_get_research_status(client: AsyncClient) -> None:
    create = await client.post(
        "/api/research", json={"query": "What is quantum computing?"}
    )
    session_id = create.json()["session_id"]

    resp = await client.get(f"/api/research/{session_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == session_id
    assert "status" in data


@pytest.mark.anyio
async def test_get_research_not_found(client: AsyncClient) -> None:
    resp = await client.get("/api/research/nonexistent-id-12345")
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_stream_research_events(client: AsyncClient) -> None:
    create = await client.post(
        "/api/research", json={"query": "What is quantum computing?"}
    )
    session_id = create.json()["session_id"]

    async with client.stream("GET", f"/api/research/{session_id}/stream") as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")

        events: list[dict] = []
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                payload = json.loads(line[len("data: ") :])
                events.append(payload)

    assert len(events) >= 2
    assert events[-1]["stage"] == "completed"
    assert all("stage" in e for e in events)
