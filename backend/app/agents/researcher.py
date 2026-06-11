"""Research worker agent: performs web search and information extraction for a sub-task.

Invoked via LangGraph ``Send`` fan-out from the orchestrator.  Each call
handles a single ``_current_sub_task`` and returns ``sources`` (Retrieval
Ledger entries) and ``findings`` to be merged by the ``operator.add`` reducer.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm.provider import get_llm

logger = logging.getLogger(__name__)

# GLM built-in web_search tool definition
WEB_SEARCH_TOOL = {
    "type": "web_search",
    "web_search": {"enable": True, "search_result": True},
}

_SEARCH_SYSTEM = "你是一个研究助手。请搜索并总结以下主题的最新信息。"

_SYNTHESIS_SYSTEM = (
    "你是研究分析师。基于以下搜索结果，提取与【{focus_area}】相关的关键发现。"
    "请以结构化方式总结关键信息点，包括事实、数据和观点。"
)

MAX_QUERIES_PER_TASK = 3


# ---------------------------------------------------------------------------
# Internal helpers (exposed for testability / mocking)
# ---------------------------------------------------------------------------


def _execute_search(query: str, llm: "ChatOpenAI") -> str:  # type: ignore[name-defined]  # noqa: F821
    """Execute a single web search query via GLM and return response content."""
    messages = [
        SystemMessage(content=_SEARCH_SYSTEM),
        HumanMessage(content=query),
    ]
    response = llm.invoke(messages, tools=[WEB_SEARCH_TOOL])
    return response.content or ""


def _synthesize_findings(focus_area: str, sources: list[dict], llm: object) -> str:
    """Use GLM worker to synthesize findings from collected sources."""
    if not sources:
        return "未找到相关来源"

    sources_text = "\n".join(
        f"- [{s.get('title', '无标题')}] {s.get('snippet', '')}" for s in sources
    )

    messages = [
        SystemMessage(content=_SYNTHESIS_SYSTEM.format(focus_area=focus_area)),
        HumanMessage(content=f"搜索结果：\n{sources_text}\n\n请总结关键发现。"),
    ]
    response = llm.invoke(messages)
    return response.content or ""


def _build_source_entry(query: str, content: str) -> dict:
    """Build a Retrieval Ledger source entry from a search query and response."""
    return {
        "url": f"search://{query}",
        "title": f"搜索: {query}",
        "snippet": content[:500] if content else "",
        "credibility_tier": "medium",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Public node function
# ---------------------------------------------------------------------------


def researcher_node(state: dict) -> dict:
    """Execute one research sub-task.

    Parameters
    ----------
    state : ResearchState (augmented with ``_current_sub_task``)
        Must contain ``_current_sub_task`` dict with keys:
        ``focus_area``, ``search_queries``, ``priority``.
        Injected by LangGraph ``Send`` in ``graph.py``.

    Returns
    -------
    dict
        Partial state update with ``sources`` and ``findings`` lists.
    """
    sub_task = state.get("_current_sub_task")
    if not sub_task:
        logger.warning("researcher_node: no _current_sub_task in state")
        return {"sources": [], "findings": []}

    focus_area = sub_task.get("focus_area", "")
    search_queries = sub_task.get("search_queries", [])[:MAX_QUERIES_PER_TASK]
    sub_task_id = sub_task.get("id", str(uuid.uuid4()))

    # No queries → empty finding with low confidence
    if not search_queries:
        return {
            "sources": [],
            "findings": [
                {
                    "sub_task_id": sub_task_id,
                    "content": "未找到相关来源",
                    "sources_used": [],
                    "confidence": 0.1,
                }
            ],
        }

    # Obtain LLM instance
    try:
        llm = get_llm("worker")
    except Exception as exc:
        logger.error("researcher_node: LLM init failed: %s", exc)
        return {
            "sources": [],
            "findings": [
                {
                    "sub_task_id": sub_task_id,
                    "content": f"LLM初始化错误: {exc}",
                    "sources_used": [],
                    "confidence": 0.0,
                }
            ],
        }

    # --- Phase 1: Execute searches ---
    sources: list[dict] = []
    for query in search_queries:
        try:
            content = _execute_search(query, llm)
            if content:
                sources.append(_build_source_entry(query, content))
        except Exception as exc:
            logger.warning("researcher_node: search query '%s' failed: %s", query, exc)

    # --- Phase 2: Synthesize findings ---
    if not sources:
        content = "未找到相关来源"
        confidence = 0.1
    else:
        try:
            content = _synthesize_findings(focus_area, sources, llm)
            confidence = 0.7
        except Exception as exc:
            logger.error("researcher_node: synthesis failed: %s", exc)
            content = f"综合分析错误: {exc}"
            confidence = 0.1

    finding = {
        "sub_task_id": sub_task_id,
        "content": content,
        "sources_used": [s["url"] for s in sources],
        "confidence": confidence,
    }

    return {"sources": sources, "findings": [finding]}
