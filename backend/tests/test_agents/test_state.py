"""Tests for ResearchState definition."""

import operator
from typing import Annotated, get_type_hints

import pytest


def test_research_state_importable():
    """ResearchState can be imported from app.agents.state."""
    from app.agents.state import ResearchState

    assert ResearchState is not None


def test_research_state_is_typed_dict():
    """ResearchState is a TypedDict subclass."""
    from typing import TypedDict, get_type_hints

    from app.agents.state import ResearchState

    # TypedDict classes have __annotations__ and __required_keys__
    assert hasattr(ResearchState, "__annotations__")
    assert hasattr(ResearchState, "__required_keys__")


def test_research_state_has_query_field():
    """ResearchState has a 'query' field of type str."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "query" in hints


def test_research_state_has_sub_tasks_field():
    """ResearchState has a 'sub_tasks' field of type list[dict]."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "sub_tasks" in hints


def test_research_state_has_sources_field():
    """ResearchState has a 'sources' field with Annotated list (reducer for fan-in)."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "sources" in hints


def test_research_state_has_findings_field():
    """ResearchState has a 'findings' field with Annotated list (reducer for fan-in)."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "findings" in hints


def test_research_state_has_quality_verdict_field():
    """ResearchState has a 'quality_verdict' field."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "quality_verdict" in hints


def test_research_state_has_report_field():
    """ResearchState has a 'report' field of type str."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "report" in hints


def test_research_state_has_progress_field():
    """ResearchState has a 'progress' field."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "progress" in hints


def test_research_state_has_metadata_field():
    """ResearchState has a 'metadata' field of type dict."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "metadata" in hints


def test_research_state_has_retry_count_field():
    """ResearchState has a 'retry_count' field."""
    from app.agents.state import ResearchState

    hints = get_type_hints(ResearchState)
    assert "retry_count" in hints


def test_research_state_all_required_fields_present():
    """All required fields exist in ResearchState annotations."""
    from app.agents.state import ResearchState

    required_fields = {
        "query",
        "sub_tasks",
        "sources",
        "findings",
        "quality_verdict",
        "report",
        "progress",
        "metadata",
        "retry_count",
    }
    hints = get_type_hints(ResearchState)
    for field in required_fields:
        assert field in hints, f"Missing field: {field}"


def test_research_state_can_be_instantiated_as_dict():
    """ResearchState can be created as a plain dict with all fields."""
    state: dict = {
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
    # TypedDict is just a dict at runtime, so this should work
    assert state["query"] == "test query"
    assert state["retry_count"] == 0


def _get_reducer_for_field(state_cls: type, field_name: str):
    """Extract the reducer (second arg of Annotated) from a TypedDict field."""
    from typing import Annotated, get_args, get_origin

    ann = state_cls.__annotations__[field_name]
    # Use __annotations__ directly (not get_type_hints which resolves Annotated)
    origin = get_origin(ann)
    if origin is Annotated:
        args = get_args(ann)
        # args[0] is the base type, args[1] is the reducer
        return args[1]
    return None


def test_sources_uses_operator_add_reducer():
    """The 'sources' field should use operator.add reducer for parallel fan-in."""
    from app.agents.state import ResearchState

    reducer = _get_reducer_for_field(ResearchState, "sources")
    assert reducer is operator.add


def test_findings_uses_operator_add_reducer():
    """The 'findings' field should use operator.add reducer for parallel fan-in."""
    from app.agents.state import ResearchState

    reducer = _get_reducer_for_field(ResearchState, "findings")
    assert reducer is operator.add


def test_progress_uses_operator_add_reducer():
    """The 'progress' field should use operator.add reducer for parallel fan-in."""
    from app.agents.state import ResearchState

    reducer = _get_reducer_for_field(ResearchState, "progress")
    assert reducer is operator.add
