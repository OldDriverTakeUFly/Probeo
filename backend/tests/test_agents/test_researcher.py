"""Tests for the researcher_node implementation.

Mocks LLM calls to avoid real GLM API requests.  Covers:
- Normal search + extraction flow
- Multiple queries
- No results handling
- Missing _current_sub_task
- LLM error handling
- Empty search_queries
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.agents.researcher import researcher_node


def _make_mock_llm(
    search_content: str = "mock search result", synth_content: str = "mock synthesis"
):
    llm = MagicMock()
    search_response = MagicMock()
    search_response.content = search_content
    synth_response = MagicMock()
    synth_response.content = synth_content
    llm.invoke.side_effect = [search_response, synth_response]
    return llm


def _make_state(
    focus_area: str = "AI agents",
    search_queries: list[str] | None = None,
    priority: int = 1,
    sub_task_id: str = "task-001",
    include_sub_task: bool = True,
) -> dict:
    state = {
        "query": "test query",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": None,
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }
    if include_sub_task:
        sub_task: dict = {
            "focus_area": focus_area,
            "search_queries": search_queries
            if search_queries is not None
            else ["AI agents overview"],
            "priority": priority,
        }
        if sub_task_id:
            sub_task["id"] = sub_task_id
        state["_current_sub_task"] = sub_task
    return state


class TestResearcherNodeNormalFlow:
    def test_returns_sources_and_findings_keys(self):
        with patch("app.agents.researcher.get_llm", return_value=_make_mock_llm()):
            result = researcher_node(_make_state(search_queries=["q1"]))
        assert "sources" in result
        assert "findings" in result

    def test_sources_have_required_fields(self):
        with patch("app.agents.researcher.get_llm", return_value=_make_mock_llm()):
            result = researcher_node(_make_state(search_queries=["test query"]))
        assert len(result["sources"]) == 1
        source = result["sources"][0]
        for key in ("url", "title", "snippet", "credibility_tier", "retrieved_at"):
            assert key in source
        assert source["credibility_tier"] == "medium"
        assert source["snippet"] == "mock search result"

    def test_findings_have_required_fields(self):
        with patch("app.agents.researcher.get_llm", return_value=_make_mock_llm()):
            result = researcher_node(_make_state(search_queries=["q"]))
        assert len(result["findings"]) == 1
        finding = result["findings"][0]
        assert "sub_task_id" in finding
        assert "content" in finding
        assert "sources_used" in finding
        assert "confidence" in finding

    def test_finding_uses_sub_task_id(self):
        with patch("app.agents.researcher.get_llm", return_value=_make_mock_llm()):
            result = researcher_node(_make_state(sub_task_id="my-task-42"))
        assert result["findings"][0]["sub_task_id"] == "my-task-42"

    def test_sources_used_references_source_urls(self):
        with patch("app.agents.researcher.get_llm", return_value=_make_mock_llm()):
            result = researcher_node(_make_state(search_queries=["q1"]))
        assert result["findings"][0]["sources_used"] == [result["sources"][0]["url"]]

    def test_confidence_is_0_7_with_results(self):
        with patch("app.agents.researcher.get_llm", return_value=_make_mock_llm()):
            result = researcher_node(_make_state(search_queries=["q"]))
        assert result["findings"][0]["confidence"] == 0.7


class TestResearcherNodeMultipleQueries:
    def test_processes_multiple_queries(self):
        llm = MagicMock()
        r1 = MagicMock()
        r1.content = "result 1"
        r2 = MagicMock()
        r2.content = "result 2"
        r3 = MagicMock()
        r3.content = "result 3"
        synth = MagicMock()
        synth.content = "synthesis of all"
        llm.invoke.side_effect = [r1, r2, r3, synth]
        with patch("app.agents.researcher.get_llm", return_value=llm):
            result = researcher_node(_make_state(search_queries=["q1", "q2", "q3"]))
        assert len(result["sources"]) == 3

    def test_limits_to_max_3_queries(self):
        llm = MagicMock()
        responses = [MagicMock(content=f"r{i}") for i in range(4)]
        synth = MagicMock()
        synth.content = "synth"
        responses.append(synth)
        llm.invoke.side_effect = responses
        with patch("app.agents.researcher.get_llm", return_value=llm):
            result = researcher_node(
                _make_state(search_queries=["q1", "q2", "q3", "q4"])
            )
        assert len(result["sources"]) == 3


class TestResearcherNodeNoResults:
    def test_empty_search_content_produces_no_source(self):
        llm = MagicMock()
        empty_resp = MagicMock()
        empty_resp.content = ""
        synth = MagicMock()
        synth.content = "no data"
        llm.invoke.side_effect = [empty_resp, synth]
        with patch("app.agents.researcher.get_llm", return_value=llm):
            result = researcher_node(_make_state(search_queries=["obscure topic"]))
        assert len(result["sources"]) == 0
        assert result["findings"][0]["content"] == "未找到相关来源"
        assert result["findings"][0]["confidence"] == 0.1

    def test_all_searches_fail_returns_low_confidence(self):
        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("API down")
        with patch("app.agents.researcher.get_llm", return_value=llm):
            result = researcher_node(_make_state(search_queries=["q1"]))
        assert len(result["sources"]) == 0
        assert result["findings"][0]["confidence"] == 0.1


class TestResearcherNodeMissingSubTask:
    def test_missing_current_sub_task_returns_empty(self):
        result = researcher_node(_make_state(include_sub_task=False))
        assert result == {"sources": [], "findings": []}

    def test_none_current_sub_task_returns_empty(self):
        state = _make_state()
        state["_current_sub_task"] = None
        result = researcher_node(state)
        assert result == {"sources": [], "findings": []}


class TestResearcherNodeEmptyQueries:
    def test_empty_search_queries_returns_low_confidence(self):
        result = researcher_node(_make_state(search_queries=[]))
        assert len(result["sources"]) == 0
        assert result["findings"][0]["content"] == "未找到相关来源"
        assert result["findings"][0]["confidence"] == 0.1


class TestResearcherNodeLLMInitError:
    def test_llm_init_failure_returns_error_finding(self):
        with patch("app.agents.researcher.get_llm", side_effect=ValueError("bad key")):
            result = researcher_node(_make_state(search_queries=["q"]))
        assert len(result["sources"]) == 0
        assert "LLM初始化错误" in result["findings"][0]["content"]
        assert result["findings"][0]["confidence"] == 0.0


class TestResearcherNodeSynthesisError:
    def test_synthesis_failure_still_returns_sources(self):
        llm = MagicMock()
        search_resp = MagicMock()
        search_resp.content = "good data"
        llm.invoke.side_effect = [search_resp, RuntimeError("synth error")]
        with patch("app.agents.researcher.get_llm", return_value=llm):
            result = researcher_node(_make_state(search_queries=["q"]))
        assert len(result["sources"]) == 1
        assert "综合分析错误" in result["findings"][0]["content"]
        assert result["findings"][0]["confidence"] == 0.1


class TestResearcherNodePartialFailure:
    def test_one_query_fails_others_succeed(self):
        llm = MagicMock()
        r1 = MagicMock()
        r1.content = "good result"
        fail_call = RuntimeError("timeout")
        r2 = MagicMock()
        r2.content = "also good"
        synth = MagicMock()
        synth.content = "combined synthesis"
        llm.invoke.side_effect = [r1, fail_call, r2, synth]
        with patch("app.agents.researcher.get_llm", return_value=llm):
            result = researcher_node(_make_state(search_queries=["q1", "q2", "q3"]))
        assert len(result["sources"]) == 2
        assert result["findings"][0]["confidence"] == 0.7
