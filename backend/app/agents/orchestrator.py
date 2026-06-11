"""Orchestrator agent: decomposes a research query into parallel sub-tasks.

Uses GLM via ChatOpenAI to break down a Chinese research question into 3-7
sub-tasks, each with a focus area, search queries, and priority.  Includes
robust fallback handling for edge cases (short query, invalid LLM output,
empty results).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from pydantic import BaseModel, Field, ValidationError

from app.agents.state import ResearchState
from app.llm.provider import get_llm
from app.llm.validation import validate_llm_output

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

MIN_QUERY_LENGTH = 10
MAX_SUB_TASKS = 7
FALLBACK_PRIORITY = 3
MAX_LLM_RETRIES = 1


class SubTaskSchema(BaseModel):
    """A single research sub-task."""

    focus_area: str
    search_queries: list[str]
    priority: int = Field(ge=1, le=5)


class DecompositionResult(BaseModel):
    """Envelope for the LLM's decomposition output (accepts up to 7 tasks)."""

    sub_tasks: list[SubTaskSchema] = Field(min_length=1, max_length=7)


class _LenientDecompositionResult(BaseModel):
    """Lenient envelope that accepts any number of sub-tasks for truncation."""

    sub_tasks: list[SubTaskSchema] = Field(min_length=1)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
你是研究项目经理，擅长将复杂研究问题分解为可并行执行的子任务。
请将用户的研究问题分解为3-7个子任务。每个子任务包含：
- focus_area: 关注的研究维度
- search_queries: 用于搜索的关键词列表（2-3个）
- priority: 优先级（1-5，5最高）

输出格式：严格的JSON对象，格式如下：
{
  "sub_tasks": [
    {
      "focus_area": "维度名称",
      "search_queries": ["关键词1", "关键词2"],
      "priority": 3
    }
  ]
}

重要：
- 只输出JSON，不要包含其他文字
- sub_tasks数组包含3-7个元素
- 每个search_queries包含2-3个关键词
- priority为1-5的整数
"""


# ---------------------------------------------------------------------------
# Fallback helpers
# ---------------------------------------------------------------------------


def _single_task_fallback(query: str) -> list[dict]:
    """Return a single sub-task wrapping the original query."""
    return [
        {
            "focus_area": query,
            "search_queries": [query],
            "priority": FALLBACK_PRIORITY,
        }
    ]


def _progress_event(stage: str, message: str) -> dict:
    """Create a progress event dict."""
    return {
        "stage": stage,
        "message": message,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Core orchestrator
# ---------------------------------------------------------------------------


def _call_llm_for_decomposition(query: str) -> list[dict]:
    """Invoke GLM to decompose *query* and return validated sub-task dicts.

    Retries once on validation failure, then falls back to a single task.
    """
    llm = get_llm("orchestrator")
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]

    last_error: Exception | None = None

    for attempt in range(1 + MAX_LLM_RETRIES):
        try:
            response = llm.invoke(messages)
            raw_output = response.content
            result = validate_llm_output(raw_output, _LenientDecompositionResult)
            sub_tasks = [task.model_dump() for task in result.sub_tasks[:MAX_SUB_TASKS]]
            if not sub_tasks:
                raise ValueError("LLM returned empty sub_tasks list")
            return sub_tasks
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
            logger.warning("Orchestrator LLM attempt %d failed: %s", attempt + 1, exc)
            continue

    # All retries exhausted — fallback
    logger.error(
        "Orchestrator LLM failed after %d attempts, using fallback: %s",
        1 + MAX_LLM_RETRIES,
        last_error,
    )
    return _single_task_fallback(query)


# ---------------------------------------------------------------------------
# Public node function
# ---------------------------------------------------------------------------


def orchestrator_node(state: ResearchState) -> dict:
    """Decompose ``state["query"]`` into ``sub_tasks``.

    Returns a partial-state dict with keys:
    - ``sub_tasks``: list of dicts with focus_area, search_queries, priority
    - ``progress``: list with a stage event

    Edge cases:
    - Query < 10 chars → error in progress, empty sub_tasks
    - LLM failure → single-task fallback
    - > 7 tasks from LLM → truncated to 7
    - 0 tasks from LLM → single-task fallback
    """
    query = state.get("query", "")

    # --- Short query guard ---
    if len(query) < MIN_QUERY_LENGTH:
        return {
            "sub_tasks": [],
            "progress": [
                _progress_event(
                    "error",
                    f"问题过短，请提供更详细的研究问题（至少{MIN_QUERY_LENGTH}个字）",
                )
            ],
        }

    # --- Normal flow: decompose via LLM ---
    progress = [
        _progress_event("decomposing", "正在分析研究问题并分解子任务..."),
    ]

    sub_tasks = _call_llm_for_decomposition(query)

    return {
        "sub_tasks": sub_tasks,
        "progress": progress,
    }
