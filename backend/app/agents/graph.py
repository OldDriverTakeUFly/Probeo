"""Build the LangGraph StateGraph for the research Orchestrator-Worker workflow.

Topology::

    START → orchestrator
      → [fan-out: Send("researcher", ...) × N]   (when sub_tasks exist)
      → writer                                     (when sub_tasks empty)
    researcher → aggregate → review
      → writer → END                              (quality passed)
      → orchestrator                              (quality failed, retry_count < 3)
      → writer → END                              (quality failed, retry_count ≥ 3, forced)
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents.nodes import (
    aggregate_node,
    orchestrator_node,
    researcher_node,
    review_node,
    writer_node,
)
from app.agents.state import ResearchState

MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------


def route_after_orchestrator(state: ResearchState) -> Any:
    """Fan-out to parallel researchers via ``Send``, or skip to writer."""
    sub_tasks = state.get("sub_tasks", [])
    if not sub_tasks:
        return "writer"

    # Each Send carries the full state so the researcher can access
    # the query and its assigned sub_task.
    return [
        Send("researcher", {**state, "_current_sub_task": task}) for task in sub_tasks
    ]


def route_after_review(state: ResearchState) -> str:
    """Decide whether to pass to writer, retry orchestrator, or force writer."""
    verdict = state.get("quality_verdict")
    retry_count = state.get("retry_count", 0)

    if verdict and verdict.get("passed", False):
        return "writer"

    if retry_count < MAX_RETRIES:
        return "orchestrator"

    # Force writer after max retries exhausted
    return "writer"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_research_graph(
    checkpointer: MemorySaver | None = None,
) -> Any:
    """Compile and return the research orchestrator-worker graph.

    Parameters
    ----------
    checkpointer
        Optional ``MemorySaver`` (or any LangGraph checkpointer) for
        persisting graph state between invocations.

    Returns
    -------
    Compiled LangGraph graph ready for ``.invoke()`` or ``.ainvoke()``.
    """
    graph = StateGraph(ResearchState)

    # --- Register nodes ---
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("aggregate", aggregate_node)
    graph.add_node("review", review_node)
    graph.add_node("writer", writer_node)

    # --- Wire edges ---
    graph.add_edge(START, "orchestrator")

    # orchestrator → fan-out researchers OR → writer (no sub_tasks)
    graph.add_conditional_edges("orchestrator", route_after_orchestrator)

    # All researchers → aggregate
    graph.add_edge("researcher", "aggregate")

    # aggregate → review
    graph.add_edge("aggregate", "review")

    # review → writer (passed) | orchestrator (retry) | writer (forced)
    graph.add_conditional_edges("review", route_after_review)

    # writer → END
    graph.add_edge("writer", END)

    return graph.compile(checkpointer=checkpointer)
