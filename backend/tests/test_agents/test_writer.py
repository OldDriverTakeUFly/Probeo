"""Tests for writer_node and aggregate_node implementations (TDD).

Covers:
- aggregate_node: passthrough with progress event
- writer_node: normal generation, citation validation, edge cases
- _validate_citations: direct unit tests for citation scrubbing
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.agents.state import ResearchState
from app.agents.writer import (
    _validate_citations,
    aggregate_node,
    writer_node,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state(**overrides) -> dict:
    """Create a minimal valid state dict for testing."""
    base: dict = {
        "query": "AI教育市场分析",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": None,
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }
    base.update(overrides)
    return base


def _mock_llm_response(content: str, total_tokens: int = 500):
    """Create a mock LLM response object."""
    response = MagicMock()
    response.content = content
    response.usage_metadata = {"total_tokens": total_tokens}
    return response


# ---------------------------------------------------------------------------
# aggregate_node tests
# ---------------------------------------------------------------------------


class TestAggregateNode:
    """aggregate_node is a passthrough that only emits a progress event."""

    def test_returns_progress_event(self):
        result = aggregate_node(_make_state())

        assert "progress" in result
        assert len(result["progress"]) == 1
        event = result["progress"][0]
        assert event["stage"] == "aggregating"
        assert "综合" in event["message"]
        assert "timestamp" in event

    def test_does_not_modify_findings_or_sources(self):
        """aggregate_node must not return findings/sources keys —
        they flow through the graph state unchanged."""
        state = _make_state(
            sources=[{"url": "https://x.com", "title": "X"}],
            findings=[{"content": "Some finding"}],
        )
        result = aggregate_node(state)

        assert "findings" not in result
        assert "sources" not in result

    def test_timestamp_is_valid_iso(self):
        result = aggregate_node(_make_state())
        ts = result["progress"][0]["timestamp"]
        # Should parse without error
        from datetime import datetime, timezone

        datetime.fromisoformat(ts)


# ---------------------------------------------------------------------------
# writer_node tests
# ---------------------------------------------------------------------------


class TestWriterNode:
    """writer_node generates a structured Markdown report."""

    @patch("app.agents.writer.get_llm")
    def test_normal_report_generation(self, mock_get_llm):
        """Happy path: findings + sources → report with metadata."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(
            "# AI教育市场分析报告\n\n"
            "## 摘要\nAI教育市场快速增长 [1]。\n\n"
            "## 市场概况\n市场规模达到千亿级 [1]。\n\n"
            "## 竞争分析\n头部企业占据主要份额 [2]。\n\n"
            "## 风险与机遇\n技术迭代带来新机遇 [1]。\n\n"
            "## 建议\n1. 关注细分市场"
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            sources=[
                {"url": "https://a.com", "title": "市场报告", "snippet": "千亿市场"},
                {"url": "https://b.com", "title": "竞品分析", "snippet": "头部企业"},
            ],
            findings=[
                {"content": "AI教育市场规模达千亿级", "sources_used": [1]},
                {"content": "头部企业占据主要市场份额", "sources_used": [2]},
            ],
        )

        result = writer_node(state)

        assert "report" in result
        assert "metadata" in result
        assert len(result["report"]) > 0
        assert result["metadata"]["source_count"] == 2
        assert result["metadata"]["token_usage"] == 500
        assert "elapsed_seconds" in result["metadata"]

        # Verify LLM invoked correctly
        mock_get_llm.assert_called_once_with("writer")
        messages = mock_llm.invoke.call_args[0][0]
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert "AI教育市场分析" in messages[1]["content"]

    @patch("app.agents.writer.get_llm")
    def test_valid_citations_preserved(self, mock_get_llm):
        """Citations [1], [2] referencing real sources are kept."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(
            "# 报告\n\n市场增长 [1]，竞争激烈 [2]"
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            sources=[
                {"url": "https://a.com", "title": "A", "snippet": "a"},
                {"url": "https://b.com", "title": "B", "snippet": "b"},
            ],
            findings=[{"content": "Finding 1"}],
        )

        result = writer_node(state)
        assert "[1]" in result["report"]
        assert "[2]" in result["report"]

    def test_empty_findings_no_llm_call(self):
        """Empty findings → fallback report without LLM invocation."""
        state = _make_state(findings=[], sources=[])

        result = writer_node(state)

        assert "信息不足" in result["report"]
        assert result["metadata"]["token_usage"] == 0
        assert result["metadata"]["source_count"] == 0

    def test_empty_findings_with_sources(self):
        """Empty findings but sources exist → still fallback report."""
        state = _make_state(
            findings=[],
            sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
        )

        result = writer_node(state)

        assert "信息不足" in result["report"]
        assert result["metadata"]["source_count"] == 1

    def test_findings_with_empty_content(self):
        """Findings with empty/missing content treated as empty."""
        state = _make_state(
            findings=[{"content": ""}, {"no_content_key": True}],
            sources=[],
        )

        result = writer_node(state)

        assert "信息不足" in result["report"]

    @patch("app.agents.writer.get_llm")
    def test_hallucinated_citation_removed(self, mock_get_llm):
        """Citation [999] referencing non-existent source is scrubbed."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(
            "# 报告\n\n数据表明 [1] 市场增长 [999] 快速 [0]"
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
            findings=[{"content": "Finding 1"}],
        )

        result = writer_node(state)

        assert "[1]" in result["report"]
        assert "[999]" not in result["report"]
        assert "[0]" not in result["report"]

    @patch("app.agents.writer.get_llm")
    def test_no_sources_adds_disclaimer(self, mock_get_llm):
        """Report without sources includes 未引用外部来源 disclaimer."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(
            "# 报告\n\n## 摘要\n基于已有信息分析。"
        )
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            sources=[],
            findings=[{"content": "Some finding"}],
        )

        result = writer_node(state)
        assert "未引用外部来源" in result["report"]

    @patch("app.agents.writer.get_llm")
    def test_llm_error_returns_error_report(self, mock_get_llm):
        """LLM exception → fallback error report."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("API error")
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
            findings=[{"content": "Finding"}],
        )

        result = writer_node(state)
        assert "报告生成失败" in result["report"]

    @patch("app.agents.writer.get_llm")
    def test_source_numbered_list_in_prompt(self, mock_get_llm):
        """Verify the user prompt contains numbered source list."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response("# Report")
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            sources=[
                {"url": "https://a.com", "title": "Alpha", "snippet": "alpha data"},
                {"url": "https://b.com", "title": "Beta", "snippet": "beta data"},
            ],
            findings=[{"content": "Finding 1"}],
        )

        writer_node(state)

        messages = mock_llm.invoke.call_args[0][0]
        user_content = messages[1]["content"]
        assert "[1]" in user_content
        assert "[2]" in user_content
        assert "Alpha" in user_content
        assert "Beta" in user_content

    @patch("app.agents.writer.get_llm")
    def test_query_included_in_prompt(self, mock_get_llm):
        """Original query appears in the user prompt."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response("# Report")
        mock_get_llm.return_value = mock_llm

        state = _make_state(
            query="大模型创业机会",
            findings=[{"content": "Finding"}],
            sources=[{"url": "https://x.com", "title": "X", "snippet": "x"}],
        )

        writer_node(state)

        messages = mock_llm.invoke.call_args[0][0]
        assert "大模型创业机会" in messages[1]["content"]


# ---------------------------------------------------------------------------
# _validate_citations unit tests
# ---------------------------------------------------------------------------


class TestValidateCitations:
    """Direct tests for the citation scrubbing helper."""

    def test_all_valid_preserved(self):
        text = "市场 [1] 增长 [2] 快速 [3]"
        assert _validate_citations(text, 3) == text

    def test_out_of_range_removed(self):
        text = "数据 [1] 表明 [5] 趋势 [999]"
        result = _validate_citations(text, 3)
        assert "[1]" in result
        assert "[5]" not in result
        assert "[999]" not in result

    def test_zero_citation_removed(self):
        text = "引用 [0] 无效"
        result = _validate_citations(text, 5)
        assert "[0]" not in result

    def test_no_citations_unchanged(self):
        text = "没有引用的纯文本内容"
        assert _validate_citations(text, 5) == text

    def test_source_count_zero_removes_all(self):
        text = "引用 [1] 全部 [2] 无效"
        result = _validate_citations(text, 0)
        assert "[1]" not in result
        assert "[2]" not in result

    def test_mixed_valid_invalid(self):
        text = "来源 [1] 可靠，[4] 不存在，[2] 正确"
        result = _validate_citations(text, 2)
        assert "[1]" in result
        assert "[2]" in result
        assert "[4]" not in result
