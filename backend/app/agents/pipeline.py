"""Research pipeline: wires LangGraph graph to async SSE progress events.

Provides ``ResearchPipeline`` which wraps the compiled graph, runs it in a
background task, and yields real-time progress via ``asyncio.Queue`` per
session.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from app.agents.graph import build_research_graph

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Progress event definitions per agent stage
# ---------------------------------------------------------------------------

_STAGE_EVENTS: dict[str, dict[str, Any]] = {
    "decomposing": {
        "stage": "decomposing",
        "message": "正在分解研究问题...",
        "progress_pct": 0.1,
    },
    "searching": {
        "stage": "searching",
        "message": "正在搜索相关资料...",
        "progress_pct": 0.3,
    },
    "aggregating": {
        "stage": "analyzing",
        "message": "正在综合分析...",
        "progress_pct": 0.6,
    },
    "reviewing": {
        "stage": "reviewing",
        "message": "正在审核报告质量...",
        "progress_pct": 0.8,
    },
    "generating": {
        "stage": "generating",
        "message": "正在生成报告...",
        "progress_pct": 0.9,
    },
}

_COMPLETED_EVENT: dict[str, Any] = {
    "stage": "completed",
    "message": "研究完成！",
    "progress_pct": 1.0,
}

_ERROR_EVENT_TEMPLATE: dict[str, Any] = {
    "stage": "error",
    "message": "研究过程中发生错误",
    "progress_pct": 0.0,
}

# Node name → progress stage key
_NODE_TO_STAGE: dict[str, str] = {
    "orchestrator": "decomposing",
    "researcher": "searching",
    "aggregate": "aggregating",
    "review": "reviewing",
    "writer": "generating",
}


def _sse_encode(event: dict[str, Any]) -> str:
    """Encode a dict as an SSE ``data:`` line."""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------------------
# State merge helper
# ---------------------------------------------------------------------------

# Keys that use Annotated[list, operator.add] reducers in ResearchState
_ADD_KEYS = frozenset({"sources", "findings", "progress"})


def _merge_partial(accumulated: dict[str, Any], partial: dict[str, Any]) -> None:
    """Merge a node's partial output into *accumulated* in-place.

    For reducer keys (sources, findings, progress), values are *extended*.
    All other keys are overwritten.
    """
    for key, value in partial.items():
        if key in _ADD_KEYS:
            existing = accumulated.get(key, [])
            if isinstance(value, list):
                accumulated[key] = existing + value
            else:
                accumulated[key] = value
        else:
            accumulated[key] = value


# ---------------------------------------------------------------------------
# ResearchPipeline
# ---------------------------------------------------------------------------


class ResearchPipeline:
    """Manages research sessions: starts graph execution, streams progress.

    All mutations happen on the asyncio event loop — no explicit locking.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._queues: dict[str, asyncio.Queue[str]] = {}
        self._graph = build_research_graph()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def start_research(self, query: str) -> str:
        """Create a session and start the LangGraph pipeline in the background.

        Returns the new ``session_id``.
        """
        session_id = str(uuid.uuid4())
        queue: asyncio.Queue[str] = asyncio.Queue()
        self._queues[session_id] = queue
        self._sessions[session_id] = {
            "session_id": session_id,
            "query": query,
            "status": "running",
            "result": None,
            "error": None,
        }

        asyncio.create_task(self._run_pipeline(session_id, query))
        return session_id

    async def get_progress(self, session_id: str) -> AsyncGenerator[str, None]:
        """Yield SSE-formatted progress events for *session_id*.

        Terminates after the ``completed`` or ``error`` terminal event.
        """
        queue = self._queues.get(session_id)
        if queue is None:
            error_event = {**_ERROR_EVENT_TEMPLATE, "message": "Session not found"}
            yield _sse_encode(error_event)
            return

        while True:
            event_str = await queue.get()
            yield event_str
            try:
                payload = json.loads(event_str[len("data: ") :].strip())
                if payload.get("stage") in ("completed", "error"):
                    break
            except (json.JSONDecodeError, KeyError):
                break

    async def get_result(self, session_id: str) -> dict[str, Any] | None:
        """Return the full session record, or ``None`` if unknown."""
        return self._sessions.get(session_id)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run_pipeline(self, session_id: str, query: str) -> None:
        """Execute the graph with ``astream(stream_mode="updates")``.

        Each yielded chunk is ``{node_name: partial_state_output}``.
        We merge partial outputs to reconstruct the final state and emit
        progress events as each node completes.
        """
        queue = self._queues[session_id]

        initial_state: dict[str, Any] = {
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

        accumulated: dict[str, Any] = dict(initial_state)
        seen_stages: set[str] = set()

        try:
            async for chunk in self._graph.astream(
                initial_state, stream_mode="updates"
            ):
                if not isinstance(chunk, dict):
                    continue
                for node_name, partial in chunk.items():
                    _merge_partial(accumulated, partial)

                    stage = _NODE_TO_STAGE.get(node_name)
                    if stage and stage not in seen_stages:
                        seen_stages.add(stage)
                        progress_event = _STAGE_EVENTS.get(stage)
                        if progress_event:
                            await queue.put(_sse_encode(progress_event))

            # --- success ---
            self._sessions[session_id]["status"] = "completed"
            self._sessions[session_id]["result"] = {
                "report": accumulated.get("report", ""),
                "sources": accumulated.get("sources", []),
                "findings": accumulated.get("findings", []),
                "metadata": accumulated.get("metadata", {}),
                "quality_verdict": accumulated.get("quality_verdict"),
            }
            await queue.put(_sse_encode(_COMPLETED_EVENT))

        except Exception as exc:
            logger.exception("Pipeline error for session %s", session_id)
            self._sessions[session_id]["status"] = "error"
            self._sessions[session_id]["error"] = str(exc)
            error_event = {
                **_ERROR_EVENT_TEMPLATE,
                "message": f"研究错误: {exc}",
            }
            await queue.put(_sse_encode(error_event))


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

pipeline = ResearchPipeline()
