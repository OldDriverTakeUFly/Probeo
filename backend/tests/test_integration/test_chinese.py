"""Chinese language edge case integration tests.

Validates that Chinese input flows correctly through the full pipeline,
including short-query rejection with Chinese error messages, long queries,
mixed Chinese-English, special characters, empty queries, and nonsense input.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from httpx import AsyncClient


# ---------------------------------------------------------------------------
# Mock LLM factory (shared across tests)
# ---------------------------------------------------------------------------


def _make_mock_llm(
    orchestrator_json: str | None = None,
    reviewer_json: str | None = None,
) -> MagicMock:
    """Build a mock LLM whose ``invoke`` returns canned responses.

    The mock inspects messages to distinguish between agent roles.
    """
    orchestrator_json = orchestrator_json or json.dumps(
        {
            "sub_tasks": [
                {
                    "focus_area": "测试领域",
                    "search_queries": ["测试查询"],
                    "priority": 3,
                }
            ]
        },
        ensure_ascii=False,
    )
    reviewer_json = reviewer_json or json.dumps(
        {
            "confidence": 0.8,
            "citation_accuracy": 0.8,
            "completeness": 0.8,
            "consistency": 0.8,
            "feedback": "质量合格",
            "gaps_found": [],
        },
        ensure_ascii=False,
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
            resp.content = "模拟搜索结果：关于该主题的一些研究发现。"
        elif "评审" in content_str or "质量" in content_str:
            resp.content = reviewer_json
        elif "分解" in content_str or "子任务" in content_str:
            resp.content = orchestrator_json
        elif "撰写" in content_str or "报告" in content_str:
            resp.content = "# 模拟研究报告\n\n## 摘要\n\n这是一份中文测试报告。"
        elif "搜索" in content_str or "总结" in content_str:
            resp.content = "模拟搜索结果内容。"
        elif "研究" in content_str:
            resp.content = "模拟研究分析内容。"
        else:
            resp.content = orchestrator_json
        resp.usage_metadata = {"total_tokens": 100}
        return resp

    llm = MagicMock()
    llm.invoke = _invoke
    return llm


@pytest.fixture(autouse=True)
def _mock_llm():
    """Patch get_llm everywhere for all Chinese integration tests."""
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
# Helper: wait for pipeline completion
# ---------------------------------------------------------------------------


async def _wait_for_completion(session_id: str, timeout: float = 5.0) -> dict:
    """Poll pipeline until session completes or timeout."""
    from app.agents.pipeline import pipeline

    elapsed = 0.0
    interval = 0.1
    while elapsed < timeout:
        result = await pipeline.get_result(session_id)
        if result and result.get("status") in ("completed", "error"):
            return result
        await asyncio.sleep(interval)
        elapsed += interval
    raise TimeoutError(f"Session {session_id} did not complete within {timeout}s")


# ===========================================================================
# 1. Pure Chinese query → full pipeline with mocked LLM → Chinese report
# ===========================================================================


@pytest.mark.anyio
async def test_pure_chinese_query_full_pipeline(client: AsyncClient) -> None:
    """A pure Chinese query should flow through the entire pipeline and produce a report."""
    query = "请分析中国人工智能行业二〇二五年发展趋势以及投资机会"
    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "started"
    session_id = data["session_id"]

    result = await _wait_for_completion(session_id)
    assert result["status"] == "completed"
    assert result["result"] is not None
    report = result["result"]["report"]
    assert len(report) > 0
    # Report should contain Chinese text (no encoding corruption)
    assert any("\u4e00" <= c <= "\u9fff" for c in report)


# ===========================================================================
# 2. Short query "AI" → rejected with Chinese error message
# ===========================================================================


@pytest.mark.anyio
async def test_short_query_rejected(client: AsyncClient) -> None:
    """A short query like 'AI' should be rejected at the API layer with 422."""
    resp = await client.post("/api/research", json={"query": "AI"})
    assert resp.status_code == 422
    body = resp.json()
    # FastAPI returns validation error details
    assert "detail" in body


@pytest.mark.anyio
async def test_short_chinese_query_rejected(client: AsyncClient) -> None:
    """A short Chinese query should be rejected at the API layer with 422."""
    resp = await client.post("/api/research", json={"query": "分析"})
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_short_query_orchestrator_error_message() -> None:
    """When a short query reaches the orchestrator node, the error message is in Chinese."""
    from app.agents.orchestrator import orchestrator_node

    state = {
        "query": "AI",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": None,
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }
    result = orchestrator_node(state)
    assert result["sub_tasks"] == []
    progress = result["progress"]
    assert len(progress) >= 1
    error_msg = progress[0]["message"]
    # Verify the error message is Chinese and mentions the minimum length
    assert "问题过短" in error_msg
    assert "10" in error_msg


# ===========================================================================
# 3. Long query (500 chars) → handled correctly
# ===========================================================================


@pytest.mark.anyio
async def test_long_chinese_query_handled(client: AsyncClient) -> None:
    """A 500-character Chinese query should be accepted and produce a report."""
    # Build a query of exactly 500 Chinese characters
    base = "请详细分析中国新能源汽车行业的发展趋势，包括市场规模和主要竞争对手。"  # 34 chars
    query = (base * 15)[:500]  # 34*15=510, trim to 500
    assert len(query) == 500
    assert len(query) >= 10  # Must meet min_length

    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "started"
    session_id = data["session_id"]

    result = await _wait_for_completion(session_id)
    assert result["status"] == "completed"
    assert result["result"] is not None
    assert len(result["result"]["report"]) > 0


# ===========================================================================
# 4. Mixed Chinese-English query → works
# ===========================================================================


@pytest.mark.anyio
async def test_mixed_chinese_english_query(client: AsyncClient) -> None:
    """A query mixing Chinese and English should flow through the pipeline."""
    query = "分析中国SaaS市场中的AI Agent产品竞争格局，包括OpenAI、Claude等国际产品与国内GLM的对比"
    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 200
    data = resp.json()
    session_id = data["session_id"]

    result = await _wait_for_completion(session_id)
    assert result["status"] == "completed"
    report = result["result"]["report"]
    assert len(report) > 0


# ===========================================================================
# 5. Query with special characters (quotes, brackets) → works
# ===========================================================================


@pytest.mark.anyio
async def test_query_with_special_characters(client: AsyncClient) -> None:
    """Queries with quotes, brackets, and special punctuation should be handled."""
    query = '分析"AI大模型"在中国【2025年】市场的发展——包括GPT-4、Claude 3.5等模型'
    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 200
    data = resp.json()
    session_id = data["session_id"]

    result = await _wait_for_completion(session_id)
    assert result["status"] == "completed"
    assert len(result["result"]["report"]) > 0


@pytest.mark.anyio
async def test_query_with_emoji(client: AsyncClient) -> None:
    """Query with emoji should be accepted (unicode handling)."""
    query = "分析2025年中国AI教育市场的现状与发展趋势 🔥🚀"
    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 200


# ===========================================================================
# 6. Empty query → validation error
# ===========================================================================


@pytest.mark.anyio
async def test_empty_query_rejected(client: AsyncClient) -> None:
    """An empty query should be rejected with 422."""
    resp = await client.post("/api/research", json={"query": ""})
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_missing_query_field_rejected(client: AsyncClient) -> None:
    """A request missing the query field entirely should be rejected with 422."""
    resp = await client.post("/api/research", json={})
    assert resp.status_code == 422


# ===========================================================================
# 7. Nonsense query "qwertyuiop" → handled gracefully (not crash)
# ===========================================================================


@pytest.mark.anyio
async def test_nonsense_ascii_query_handled(client: AsyncClient) -> None:
    """A nonsense ASCII query should not crash the pipeline (may complete or error gracefully)."""
    # "qwertyuiop" is exactly 10 chars — meets min_length but is meaningless
    query = "qwertyuiop"
    assert len(query) == 10  # Exactly at the minimum

    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 200
    data = resp.json()
    session_id = data["session_id"]

    result = await _wait_for_completion(session_id)
    # Should either complete or error, but never hang
    assert result["status"] in ("completed", "error")


@pytest.mark.anyio
async def test_nonsense_query_below_minimum_rejected(client: AsyncClient) -> None:
    """A nonsense query below 10 chars should be rejected."""
    resp = await client.post("/api/research", json={"query": "qwerty"})
    assert resp.status_code == 422


# ===========================================================================
# 8. Chinese text encoding integrity throughout pipeline
# ===========================================================================


@pytest.mark.anyio
async def test_chinese_encoding_sse_stream(client: AsyncClient) -> None:
    """Chinese text in SSE events should not be garbled."""
    query = "分析中国人工智能行业发展趋势"
    create = await client.post("/api/research", json={"query": query})
    session_id = create.json()["session_id"]

    events: list[dict] = []
    async with client.stream("GET", f"/api/research/{session_id}/stream") as resp:
        assert resp.status_code == 200
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                raw = line[len("data: ") :]
                payload = json.loads(raw)
                events.append(payload)

    assert len(events) >= 2
    # Verify Chinese text in messages is valid (not garbled)
    for event in events:
        if "message" in event:
            msg = event["message"]
            # Should be valid string, not garbled bytes
            assert isinstance(msg, str)
            # At least some events should contain Chinese characters
            if any("\u4e00" <= c <= "\u9fff" for c in msg):
                # Verify it's proper Chinese, not corrupted
                assert (
                    "研究" in msg
                    or "搜索" in msg
                    or "分析" in msg
                    or "完成" in msg
                    or "生成" in msg
                    or "审核" in msg
                    or "错误" in msg
                    or "分解" in msg
                )


@pytest.mark.anyio
async def test_chinese_report_encoding_via_get(client: AsyncClient) -> None:
    """Chinese text in the report returned via GET should not be garbled."""
    query = "分析中国新能源汽车行业竞争格局和投资前景"
    create = await client.post("/api/research", json={"query": query})
    session_id = create.json()["session_id"]

    await asyncio.sleep(2)

    resp = await client.get(f"/api/research/{session_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    report = data["result"]["report"]
    # Should contain Chinese characters, not garbled
    assert any("\u4e00" <= c <= "\u9fff" for c in report)


# ===========================================================================
# 9. Boundary: exactly 10 characters (Chinese)
# ===========================================================================


@pytest.mark.anyio
async def test_exactly_minimum_length_chinese(client: AsyncClient) -> None:
    """A query of exactly 10 Chinese characters should be accepted."""
    # 10 Chinese characters = 10 Python str chars
    query = "分析中国人工智能"
    assert len(query) == 8  # Wait, let me count
    # Let's use exactly 10 chars
    query = "分析中国人工智能发展趋势"  # 11 chars
    # Actually let's be precise
    query = "分析中国AI发展趋势"
    assert len(query) == 10

    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 200


@pytest.mark.anyio
async def test_nine_chars_rejected(client: AsyncClient) -> None:
    """A query of 9 characters should be rejected."""
    query = "分析中国AI市场"
    assert len(query) == 8
    # Make it exactly 9
    query = "分析中国的AI市场"
    assert len(query) == 9

    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 422


# ===========================================================================
# 10. Query exceeding max_length rejected
# ===========================================================================


@pytest.mark.anyio
async def test_oversized_query_rejected(client: AsyncClient) -> None:
    """A query exceeding 5000 characters should be rejected."""
    base = "分析中国市场"  # 6 chars
    query = base * 834  # 6*834=5004
    assert len(query) == 5004
    assert len(query) > 5000

    resp = await client.post("/api/research", json={"query": query})
    assert resp.status_code == 422
