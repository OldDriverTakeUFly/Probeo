"""Research workflow state definition for the Orchestrator-Worker graph.

Uses TypedDict with Annotated fields and operator.add reducers for
parallel fan-in from multiple researcher workers via LangGraph's Send API.
"""

import operator
from typing import Annotated, TypedDict


class ResearchState(TypedDict):
    """State flowing through the Orchestrator-Worker research graph.

    Fields that receive data from parallel workers use ``Annotated[list[dict], operator.add]``
    so that LangGraph merges worker outputs by appending rather than overwriting.

    Topology::

        START → orchestrator → [fan-out researchers via Send] → aggregate → review
          → (passed → writer → END)
          → (failed & retry < 3 → orchestrator)
          → (failed & retry ≥ 3 → writer forced → END)
    """

    # --- Input ---
    query: str

    # --- Orchestrator output ---
    sub_tasks: list[dict]
    """Each entry: {focus_area, search_queries, priority}."""

    # --- Parallel fan-in fields (reducer: append) ---
    sources: Annotated[list[dict], operator.add]
    """Retrieval Ledger entries: {url, title, snippet, credibility_tier, retrieved_at}."""

    findings: Annotated[list[dict], operator.add]
    """Each entry: {sub_task_id, content, sources_used, confidence}."""

    # --- Review output ---
    quality_verdict: dict | None
    """{passed, feedback, confidence, needs_revision_fields}."""

    # --- Writer output ---
    report: str

    # --- Observability ---
    progress: Annotated[list[dict], operator.add]
    """{stage, message, timestamp}."""

    metadata: dict
    """{token_usage, elapsed_seconds, cost_yuan}."""

    # --- Retry control ---
    retry_count: int
