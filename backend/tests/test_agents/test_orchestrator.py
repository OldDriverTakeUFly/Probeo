"""Tests for the orchestrator agent node.

Covers:
- Normal decomposition (mock returns 5 sub-tasks)
- Short query rejection (< 10 chars)
- Invalid JSON from LLM → fallback to single task
- Empty sub-tasks from LLM → fallback to single task
- Truncation of > 7 sub-tasks
- Re-exported correctly from nodes.py
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from app.agents.orchestrator import (
    DecompositionResult,
    SubTaskSchema,
    _single_task_fallback,
    orchestrator_node,
)
from app.agents.state import ResearchState


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------


def _make_state(query: str = "人工智能在医疗领域的应用现状和未来发展趋势") -> dict:
    return {
        "query": query,
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": None,
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }


def _mock_llm_response(sub_tasks: list[dict]) -> MagicMock:
    """Create a mock LLM that returns *sub_tasks* as a JSON string."""
    payload = {"sub_tasks": sub_tasks}
    mock_response = MagicMock()
    mock_response.content = json.dumps(payload, ensure_ascii=False)
    return mock_response


def _five_sub_tasks() -> list[dict]:
    return [
        {
            "focus_area": f"维度{i}",
            "search_queries": [f"关键词{i}a", f"关键词{i}b"],
            "priority": i + 1,
        }
        for i in range(5)
    ]


# ---------------------------------------------------------------------------
# Tests: normal decomposition
# ---------------------------------------------------------------------------


@patch("app.agents.orchestrator.get_llm")
def test_normal_decomposition_returns_subtasks(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _mock_llm_response(_five_sub_tasks())
    mock_get_llm.return_value = mock_llm

    result = orchestrator_node(_make_state())

    assert "sub_tasks" in result
    assert len(result["sub_tasks"]) == 5
    for task in result["sub_tasks"]:
        assert "focus_area" in task
        assert "search_queries" in task
        assert "priority" in task
        assert isinstance(task["search_queries"], list)
        assert 1 <= task["priority"] <= 5


@patch("app.agents.orchestrator.get_llm")
def test_normal_decomposition_has_progress(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _mock_llm_response(_five_sub_tasks())
    mock_get_llm.return_value = mock_llm

    result = orchestrator_node(_make_state())

    assert "progress" in result
    assert len(result["progress"]) == 1
    assert result["progress"][0]["stage"] == "decomposing"


@patch("app.agents.orchestrator.get_llm")
def test_normal_decomposition_calls_get_llm_with_orchestrator_role(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _mock_llm_response(_five_sub_tasks())
    mock_get_llm.return_value = mock_llm

    orchestrator_node(_make_state())

    mock_get_llm.assert_called_once_with("orchestrator")


@patch("app.agents.orchestrator.get_llm")
def test_normal_decomposition_sends_system_and_user_messages(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _mock_llm_response(_five_sub_tasks())
    mock_get_llm.return_value = mock_llm

    orchestrator_node(_make_state())

    call_args = mock_llm.invoke.call_args[0][0]
    assert len(call_args) == 2
    assert call_args[0]["role"] == "system"
    assert call_args[1]["role"] == "user"


# ---------------------------------------------------------------------------
# Tests: short query rejection
# ---------------------------------------------------------------------------


def test_short_query_returns_empty_subtasks():
    result = orchestrator_node(_make_state(query="短问题"))

    assert result["sub_tasks"] == []


def test_short_query_returns_error_progress():
    result = orchestrator_node(_make_state(query="短问题"))

    assert len(result["progress"]) == 1
    assert result["progress"][0]["stage"] == "error"
    assert "问题过短" in result["progress"][0]["message"]


def test_short_query_does_not_call_llm():
    with patch("app.agents.orchestrator.get_llm") as mock_get_llm:
        orchestrator_node(_make_state(query="短问题"))
        mock_get_llm.assert_not_called()


def test_exactly_10_chars_is_accepted():
    query_10 = "一二三四五六七八九十"  # exactly 10 chars
    with patch("app.agents.orchestrator.get_llm") as mock_get_llm:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(_five_sub_tasks())
        mock_get_llm.return_value = mock_llm

        result = orchestrator_node(_make_state(query=query_10))
        assert len(result["sub_tasks"]) > 0


def test_9_chars_is_rejected():
    query_9 = "一二三四五六七八九"  # 9 chars
    result = orchestrator_node(_make_state(query=query_9))
    assert result["sub_tasks"] == []


# ---------------------------------------------------------------------------
# Tests: invalid JSON fallback
# ---------------------------------------------------------------------------


@patch("app.agents.orchestrator.get_llm")
def test_invalid_json_falls_back_to_single_task(mock_get_llm):
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "this is not json at all"
    mock_llm.invoke.return_value = mock_response
    mock_get_llm.return_value = mock_llm

    result = orchestrator_node(_make_state())

    assert len(result["sub_tasks"]) == 1
    assert result["sub_tasks"][0]["priority"] == 3


@patch("app.agents.orchestrator.get_llm")
def test_invalid_json_fallback_preserves_query_as_focus(mock_get_llm):
    query = "人工智能在医疗领域的应用现状和未来发展趋势"
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "garbage output"
    mock_llm.invoke.return_value = mock_response
    mock_get_llm.return_value = mock_llm

    result = orchestrator_node(_make_state(query=query))

    assert result["sub_tasks"][0]["focus_area"] == query
    assert result["sub_tasks"][0]["search_queries"] == [query]


# ---------------------------------------------------------------------------
# Tests: empty sub-tasks from LLM
# ---------------------------------------------------------------------------


@patch("app.agents.orchestrator.get_llm")
def test_empty_subtasks_falls_back_to_single_task(mock_get_llm):
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = json.dumps({"sub_tasks": []})
    mock_llm.invoke.return_value = mock_response
    mock_get_llm.return_value = mock_llm

    result = orchestrator_node(_make_state())

    assert len(result["sub_tasks"]) == 1
    assert result["sub_tasks"][0]["priority"] == 3


# ---------------------------------------------------------------------------
# Tests: truncation of > 7 sub-tasks
# ---------------------------------------------------------------------------


@patch("app.agents.orchestrator.get_llm")
def test_more_than_7_subtasks_are_truncated(mock_get_llm):
    ten_tasks = [
        {
            "focus_area": f"维度{i}",
            "search_queries": [f"关键词{i}"],
            "priority": 3,
        }
        for i in range(10)
    ]
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _mock_llm_response(ten_tasks)
    mock_get_llm.return_value = mock_llm

    result = orchestrator_node(_make_state())

    assert len(result["sub_tasks"]) == 7


# ---------------------------------------------------------------------------
# Tests: retry behaviour
# ---------------------------------------------------------------------------


@patch("app.agents.orchestrator.get_llm")
def test_retries_once_on_invalid_json_then_succeeds(mock_get_llm):
    mock_llm = MagicMock()
    bad_response = MagicMock()
    bad_response.content = "not json"
    good_tasks = [
        {
            "focus_area": "维度1",
            "search_queries": ["关键词1"],
            "priority": 3,
        }
    ]
    good_response = _mock_llm_response(good_tasks)
    mock_llm.invoke.side_effect = [bad_response, good_response]
    mock_get_llm.return_value = mock_llm

    result = orchestrator_node(_make_state())

    assert mock_llm.invoke.call_count == 2
    assert len(result["sub_tasks"]) == 1


@patch("app.agents.orchestrator.get_llm")
def test_retries_exhausted_falls_back(mock_get_llm):
    mock_llm = MagicMock()
    bad_response = MagicMock()
    bad_response.content = "still not json"
    mock_llm.invoke.side_effect = [bad_response, bad_response]
    mock_get_llm.return_value = mock_llm

    result = orchestrator_node(_make_state())

    assert mock_llm.invoke.call_count == 2
    assert len(result["sub_tasks"]) == 1
    assert result["sub_tasks"][0]["focus_area"] == _make_state()["query"]


# ---------------------------------------------------------------------------
# Tests: re-export from nodes.py
# ---------------------------------------------------------------------------


def test_orchestrator_node_importable_from_nodes():
    from app.agents.nodes import orchestrator_node as nodes_orchestrator

    assert nodes_orchestrator is orchestrator_node


def test_orchestrator_node_does_not_raise_not_implemented():
    with patch("app.agents.orchestrator.get_llm") as mock_get_llm:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _mock_llm_response(_five_sub_tasks())
        mock_get_llm.return_value = mock_llm

        result = orchestrator_node(_make_state())
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# Tests: Pydantic schemas
# ---------------------------------------------------------------------------


def test_sub_task_schema_validates_correct_data():
    task = SubTaskSchema(
        focus_area="技术维度", search_queries=["AI", "医疗"], priority=4
    )
    assert task.focus_area == "技术维度"
    assert len(task.search_queries) == 2
    assert task.priority == 4


def test_sub_task_schema_rejects_invalid_priority():
    with pytest.raises(Exception):
        SubTaskSchema(focus_area="test", search_queries=["a"], priority=0)


def test_sub_task_schema_rejects_priority_above_5():
    with pytest.raises(Exception):
        SubTaskSchema(focus_area="test", search_queries=["a"], priority=6)


def test_decomposition_result_rejects_empty_subtasks():
    with pytest.raises(Exception):
        DecompositionResult(sub_tasks=[])


def test_decomposition_result_rejects_more_than_7_subtasks():
    tasks = [
        SubTaskSchema(focus_area=f"t{i}", search_queries=["a"], priority=3)
        for i in range(8)
    ]
    with pytest.raises(Exception):
        DecompositionResult(sub_tasks=tasks)


# ---------------------------------------------------------------------------
# Tests: fallback helper
# ---------------------------------------------------------------------------


def test_single_task_fallback_structure():
    query = "test query"
    result = _single_task_fallback(query)
    assert len(result) == 1
    assert result[0]["focus_area"] == query
    assert result[0]["search_queries"] == [query]
    assert result[0]["priority"] == 3
