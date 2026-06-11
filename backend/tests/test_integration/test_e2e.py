"""End-to-end integration tests: real pipeline with mocked LLM.

Uses ``unittest.mock.patch`` to stub out ``get_llm`` so no real GLM API
calls are made, while exercising the full FastAPI → pipeline → LangGraph
→ agent node stack.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from httpx import AsyncClient

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_mock_llm(
    orchestrator_json: str | None = None,
    reviewer_json: str | None = None,
) -> MagicMock:
    """Build a mock LLM whose ``invoke`` returns appropriate canned responses.

    The mock inspects the ``messages`` argument to distinguish between
    orchestrator / researcher / reviewer / writer calls.
    """
    orchestrator_json = (
        orchestrator_json
        or '{"sub_tasks": [{"focus_area": "test area", "search_queries": ["test query"], "priority": 3}]}'
    )
    reviewer_json = (
        reviewer_json
        or '{"confidence": 0.8, "citation_accuracy": 0.8, "completeness": 0.8, "consistency": 0.8, "feedback": "ok", "gaps_found": []}'
    )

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
            resp.content = reviewer_json
        elif "分解" in content_str or "子任务" in content_str:
            resp.content = orchestrator_json
        elif "撰写" in content_str or "报告" in content_str:
            resp.content = "# Mock Research Report\n\n## 摘要\n\nThis is a test report."
        elif "搜索" in content_str or "总结" in content_str:
            resp.content = "Mock search result."
        elif "研究" in content_str:
            resp.content = "Mock research analysis content."
        else:
            resp.content = orchestrator_json
        resp.usage_metadata = {"total_tokens": 100}
        return resp

    llm = MagicMock()
    llm.invoke = _invoke
    return llm


@pytest.fixture(autouse=True)
def _mock_llm():
    """Patch get_llm everywhere for all integration tests."""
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
    """Reset pipeline singleton state between tests."""
    from app.agents.pipeline import pipeline

    pipeline._sessions.clear()
    pipeline._queues.clear()
    yield
    pipeline._sessions.clear()
    pipeline._queues.clear()


# ---------------------------------------------------------------------------
# Tests: POST /api/research starts real pipeline
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_create_research_starts_pipeline(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/research",
        json={"query": "请分析中国人工智能行业2024年发展趋势和投资机会"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "started"
    assert "session_id" in data


@pytest.mark.anyio
async def test_create_research_short_query_returns_422(client: AsyncClient) -> None:
    resp = await client.post("/api/research", json={"query": "short"})
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Tests: GET /api/research/{id} returns completed report
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_get_research_returns_result_after_completion(
    client: AsyncClient,
) -> None:
    import asyncio

    create = await client.post(
        "/api/research",
        json={"query": "请分析中国人工智能行业2024年发展趋势和投资机会"},
    )
    session_id = create.json()["session_id"]

    await asyncio.sleep(2)

    resp = await client.get(f"/api/research/{session_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["result"] is not None
    assert "report" in data["result"]


@pytest.mark.anyio
async def test_get_research_not_found(client: AsyncClient) -> None:
    resp = await client.get("/api/research/nonexistent-session-id")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Tests: GET /api/research/{id}/stream emits real SSE events
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_stream_emits_progress_events(client: AsyncClient) -> None:
    create = await client.post(
        "/api/research",
        json={"query": "请分析中国人工智能行业2024年发展趋势和投资机会"},
    )
    session_id = create.json()["session_id"]

    events: list[dict] = []
    async with client.stream("GET", f"/api/research/{session_id}/stream") as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                payload = json.loads(line[len("data: ") :])
                events.append(payload)

    assert len(events) >= 2
    stages = [e["stage"] for e in events]
    assert "completed" in stages
    assert all("stage" in e for e in events)
    assert all("progress_pct" in e for e in events)


@pytest.mark.anyio
async def test_stream_not_found(client: AsyncClient) -> None:
    resp = await client.get("/api/research/nonexistent/stream")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Tests: graceful degradation on agent failure
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_pipeline_graceful_error_on_llm_failure(
    client: AsyncClient,
) -> None:
    """When get_llm raises, pipeline emits an error event and sets status=error."""
    import asyncio

    with (
        patch("app.agents.orchestrator.get_llm", side_effect=RuntimeError("LLM down")),
        patch("app.agents.researcher.get_llm", side_effect=RuntimeError("LLM down")),
        patch("app.agents.reviewer.get_llm", side_effect=RuntimeError("LLM down")),
        patch("app.agents.writer.get_llm", side_effect=RuntimeError("LLM down")),
    ):
        create = await client.post(
            "/api/research",
            json={"query": "请分析中国人工智能行业2024年发展趋势和投资机会"},
        )
        session_id = create.json()["session_id"]

        await asyncio.sleep(1)

        resp = await client.get(f"/api/research/{session_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "error"
        assert data["error"] is not None


@pytest.mark.anyio
async def test_pipeline_sse_error_event_on_failure(
    client: AsyncClient,
) -> None:
    """SSE stream emits an error event when the pipeline fails."""
    with (
        patch("app.agents.orchestrator.get_llm", side_effect=RuntimeError("LLM down")),
        patch("app.agents.researcher.get_llm", side_effect=RuntimeError("LLM down")),
        patch("app.agents.reviewer.get_llm", side_effect=RuntimeError("LLM down")),
        patch("app.agents.writer.get_llm", side_effect=RuntimeError("LLM down")),
    ):
        create = await client.post(
            "/api/research",
            json={"query": "请分析中国人工智能行业2024年发展趋势和投资机会"},
        )
        session_id = create.json()["session_id"]

        events: list[dict] = []
        async with client.stream("GET", f"/api/research/{session_id}/stream") as resp:
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    payload = json.loads(line[len("data: ") :])
                    events.append(payload)

        assert len(events) >= 1
        stages = [e["stage"] for e in events]
        assert "error" in stages
