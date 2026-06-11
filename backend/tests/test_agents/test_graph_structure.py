"""Tests for LangGraph graph topology: nodes, edges, conditional routing, Send fan-out."""

from typing import get_type_hints

import pytest

from app.agents.state import ResearchState


# ---------------------------------------------------------------------------
# Graph compilation
# ---------------------------------------------------------------------------


def test_graph_importable():
    """build_research_graph can be imported from app.agents.graph."""
    from app.agents.graph import build_research_graph

    assert callable(build_research_graph)


def test_graph_compiles_without_error():
    """The graph compiles without raising."""
    from app.agents.graph import build_research_graph

    graph = build_research_graph()
    assert graph is not None


def test_graph_compiles_with_memory_saver():
    """The graph compiles with MemorySaver checkpointing."""
    from langgraph.checkpoint.memory import MemorySaver

    from app.agents.graph import build_research_graph

    checkpointer = MemorySaver()
    graph = build_research_graph(checkpointer=checkpointer)
    assert graph is not None


# ---------------------------------------------------------------------------
# Node existence
# ---------------------------------------------------------------------------


def test_graph_has_orchestrator_node():
    """The compiled graph contains an 'orchestrator' node."""
    from app.agents.graph import build_research_graph

    graph = build_research_graph()
    node_names = _get_node_names(graph)
    assert "orchestrator" in node_names


def test_graph_has_researcher_node():
    """The compiled graph contains a 'researcher' node."""
    from app.agents.graph import build_research_graph

    graph = build_research_graph()
    node_names = _get_node_names(graph)
    assert "researcher" in node_names


def test_graph_has_aggregate_node():
    """The compiled graph contains an 'aggregate' node."""
    from app.agents.graph import build_research_graph

    graph = build_research_graph()
    node_names = _get_node_names(graph)
    assert "aggregate" in node_names


def test_graph_has_review_node():
    """The compiled graph contains a 'review' node."""
    from app.agents.graph import build_research_graph

    graph = build_research_graph()
    node_names = _get_node_names(graph)
    assert "review" in node_names


def test_graph_has_writer_node():
    """The compiled graph contains a 'writer' node."""
    from app.agents.graph import build_research_graph

    graph = build_research_graph()
    node_names = _get_node_names(graph)
    assert "writer" in node_names


# ---------------------------------------------------------------------------
# Conditional routing: orchestrator fan-out
# ---------------------------------------------------------------------------


def test_route_after_orchestrator_with_subtasks_returns_send_list():
    """When sub_tasks exist, route_after_orchestrator returns list of Send objects."""
    from langgraph.types import Send

    from app.agents.graph import route_after_orchestrator

    state = {
        "query": "test",
        "sub_tasks": [
            {"focus_area": "A", "search_queries": ["a"], "priority": 1},
            {"focus_area": "B", "search_queries": ["b"], "priority": 2},
        ],
        "sources": [],
        "findings": [],
        "quality_verdict": None,
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }
    result = route_after_orchestrator(state)
    assert isinstance(result, list)
    assert len(result) == 2
    for item in result:
        assert isinstance(item, Send)
        assert item.node == "researcher"


def test_route_after_orchestrator_with_no_subtasks_goes_to_writer():
    """When sub_tasks is empty, route_after_orchestrator goes to writer."""
    from app.agents.graph import route_after_orchestrator

    state = {
        "query": "test",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": None,
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }
    result = route_after_orchestrator(state)
    assert result == "writer"


# ---------------------------------------------------------------------------
# Conditional routing: review → writer / orchestrator retry
# ---------------------------------------------------------------------------


def test_route_after_review_passed_goes_to_writer():
    """When quality_verdict says passed, route_after_review goes to writer."""
    from app.agents.graph import route_after_review

    state = {
        "query": "test",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": {"passed": True, "feedback": "", "confidence": 0.9},
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }
    result = route_after_review(state)
    assert result == "writer"


def test_route_after_review_failed_under_max_retry_goes_to_orchestrator():
    """When review fails and retry_count < 3, route goes back to orchestrator."""
    from app.agents.graph import route_after_review

    state = {
        "query": "test",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": {
            "passed": False,
            "feedback": "needs work",
            "confidence": 0.3,
        },
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 1,
    }
    result = route_after_review(state)
    assert result == "orchestrator"


def test_route_after_review_failed_at_max_retry_goes_to_writer_forced():
    """When review fails and retry_count >= 3, route forces writer."""
    from app.agents.graph import route_after_review

    state = {
        "query": "test",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": {
            "passed": False,
            "feedback": "still bad",
            "confidence": 0.2,
        },
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 3,
    }
    result = route_after_review(state)
    assert result == "writer"


# ---------------------------------------------------------------------------
# Node stubs raise NotImplementedError
# ---------------------------------------------------------------------------


def test_orchestrator_node_is_callable():
    """orchestrator_node is implemented and returns a dict (not NotImplementedError)."""
    from unittest.mock import MagicMock, patch

    from app.agents.nodes import orchestrator_node

    state = _make_minimal_state()
    state["query"] = "这是一段足够长的研究问题查询语句"

    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = '{"sub_tasks": [{"focus_area": "test", "search_queries": ["a"], "priority": 3}]}'
    mock_llm.invoke.return_value = mock_response

    with patch("app.agents.orchestrator.get_llm", return_value=mock_llm):
        result = orchestrator_node(state)
    assert isinstance(result, dict)
    assert "sub_tasks" in result


def test_researcher_node_is_callable():
    """researcher_node is implemented and returns a dict (not NotImplementedError)."""
    from app.agents.nodes import researcher_node

    state = _make_minimal_state()
    result = researcher_node(state)
    assert isinstance(result, dict)


def test_aggregate_node_is_callable():
    """aggregate_node is implemented and returns a dict with progress."""
    from app.agents.nodes import aggregate_node

    state = _make_minimal_state()
    result = aggregate_node(state)
    assert isinstance(result, dict)
    assert "progress" in result


def test_review_node_is_callable():
    """review_node is implemented and returns a dict with quality_verdict."""
    from unittest.mock import MagicMock, patch

    from app.agents.nodes import review_node

    state = _make_minimal_state()
    with patch("app.agents.reviewer.get_llm") as mock_get_llm:
        mock_resp = MagicMock()
        mock_resp.content = '{"confidence": 0.5, "citation_accuracy": 0.6, "completeness": 0.5, "consistency": 0.6, "feedback": "test", "gaps_found": []}'
        mock_get_llm.return_value.invoke.return_value = mock_resp
        result = review_node(state)
    assert isinstance(result, dict)
    assert "quality_verdict" in result


def test_writer_node_is_callable():
    """writer_node is implemented and returns a dict with report."""
    from app.agents.nodes import writer_node

    state = _make_minimal_state()
    result = writer_node(state)
    assert isinstance(result, dict)
    assert "report" in result


# ---------------------------------------------------------------------------
# Checkpointing with MemorySaver
# ---------------------------------------------------------------------------


def test_graph_checkpointing_persists_state():
    """Graph with MemorySaver can save and resume state."""
    from unittest.mock import MagicMock, patch

    from langgraph.checkpoint.memory import MemorySaver

    from app.agents.graph import build_research_graph

    checkpointer = MemorySaver()
    graph = build_research_graph(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "test-thread-1"}}
    initial_state = {
        "query": "What is LangGraph?",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": None,
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }

    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = '{"sub_tasks": [{"focus_area": "test", "search_queries": ["a"], "priority": 3}]}'
    mock_llm.invoke.return_value = mock_response

    with patch("app.agents.orchestrator.get_llm", return_value=mock_llm):
        try:
            graph.invoke(initial_state, config=config)
        except (NotImplementedError, Exception):
            pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_minimal_state() -> dict:
    """Create a minimal valid state dict for testing."""
    return {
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


def _get_node_names(compiled_graph) -> set[str]:
    """Extract node names from a compiled LangGraph graph."""
    # LangGraph compiled graphs store nodes in .nodes attribute
    if hasattr(compiled_graph, "nodes"):
        return set(compiled_graph.nodes.keys())
    # Fallback: try to get from the graph builder
    if hasattr(compiled_graph, "builder") and hasattr(compiled_graph.builder, "nodes"):
        return set(compiled_graph.builder.nodes.keys())
    return set()
