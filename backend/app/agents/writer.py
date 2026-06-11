"""Report Writer Agent: aggregate_node and writer_node implementations.

- **aggregate_node**: passthrough that emits a progress event.
- **writer_node**: generates a structured Markdown report via LLM,
  with citation validation against the Retrieval Ledger.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone

from app.agents.state import ResearchState
from app.llm.provider import get_llm

# ---------------------------------------------------------------------------
# System prompt for the writer LLM
# ---------------------------------------------------------------------------

WRITER_SYSTEM_PROMPT = (
    "你是研究报告撰写专家。基于提供的研究发现，撰写一份面向创业者的结构化报告。\n"
    "\n"
    "要求：\n"
    "1. 报告必须包含以下章节：摘要、市场概况、竞争分析、风险与机遇、建议\n"
    "2. 所有引用必须使用 [编号] 格式，编号对应来源列表中的序号\n"
    "3. 只能引用来源列表中存在的来源，不得编造引用\n"
    "4. 语言简洁专业，面向创业者/运营人员\n"
    "5. 建议部分给出3-5条可操作的具体建议\n"
    "6. 摘要不超过200字"
)


# ---------------------------------------------------------------------------
# aggregate_node
# ---------------------------------------------------------------------------


def aggregate_node(state: ResearchState) -> dict:  # noqa: ARG001
    """Passthrough node that records aggregation progress.

    The real merge happens in ``writer_node`` which has full context.
    This node simply adds a progress event so the UI can show status.
    """
    return {
        "progress": [
            {
                "stage": "aggregating",
                "message": "正在综合研究发现...",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ]
    }


# ---------------------------------------------------------------------------
# writer_node
# ---------------------------------------------------------------------------


def writer_node(state: ResearchState) -> dict:
    """Generate a structured Markdown report from findings and sources.

    * Calls the LLM (writer role) with a system prompt + numbered source
      list + all findings + the original query.
    * Post-processes the response to remove any ``[N]`` citation where *N*
      is outside the valid source range.
    * Handles edge cases: empty findings, no sources, LLM errors.
    """
    findings = state.get("findings", [])
    sources = state.get("sources", [])
    query = state.get("query", "")

    start_time = time.time()

    # --- Build findings text -------------------------------------------
    findings_parts: list[str] = []
    for f in findings:
        content = f.get("content", "")
        if content:
            findings_parts.append(content)
    findings_text = "\n\n".join(findings_parts)

    # --- Edge case: nothing to report ----------------------------------
    if not findings_text.strip():
        elapsed = time.time() - start_time
        return {
            "report": _build_no_findings_report(query),
            "metadata": {
                "token_usage": 0,
                "elapsed_seconds": round(elapsed, 2),
                "source_count": len(sources),
            },
        }

    # --- Build numbered source list ------------------------------------
    source_lines: list[str] = []
    for i, src in enumerate(sources, 1):
        title = src.get("title", "无标题")
        url = src.get("url", "")
        snippet = src.get("snippet", "")
        source_lines.append(f"[{i}] {title} - {url}\n    {snippet}")
    source_list = "\n".join(source_lines) if source_lines else "（无外部来源）"

    # --- Build user prompt ---------------------------------------------
    user_prompt = (
        f"## 原始问题\n{query}\n\n"
        f"## 来源列表\n{source_list}\n\n"
        f"## 研究发现\n{findings_text}\n\n"
        "请基于以上研究发现，撰写结构化报告。"
    )

    # --- Call LLM ------------------------------------------------------
    report: str
    token_usage: int = 0
    try:
        llm = get_llm("writer")
        response = llm.invoke(
            [
                {"role": "system", "content": WRITER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
        )
        report = response.content
        meta = getattr(response, "usage_metadata", None) or {}
        token_usage = meta.get("total_tokens", 0) if isinstance(meta, dict) else 0
    except Exception:
        report = "# 报告生成失败\n\n报告生成过程中发生错误，请稍后重试。"

    # --- Post-process: validate citations ------------------------------
    report = _validate_citations(report, len(sources))

    # --- No sources disclaimer -----------------------------------------
    if not sources:
        report = report.rstrip() + "\n\n---\n*注：本报告未引用外部来源*"

    elapsed = time.time() - start_time

    return {
        "report": report,
        "metadata": {
            "token_usage": token_usage,
            "elapsed_seconds": round(elapsed, 2),
            "source_count": len(sources),
        },
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validate_citations(report: str, source_count: int) -> str:
    """Remove ``[N]`` citations where *N* is out of the valid range.

    Valid range: ``1 <= N <= source_count``.
    """

    def _replacer(match: re.Match) -> str:
        num = int(match.group(1))
        if 1 <= num <= source_count:
            return match.group(0)
        return ""

    return re.sub(r"\[(\d+)\]", _replacer, report)


def _build_no_findings_report(query: str) -> str:
    """Fallback report when no findings were collected."""
    return (
        f"# 研究报告\n\n"
        f"## 关于：{query}\n\n"
        f"**信息不足，无法生成完整报告。**\n\n"
        "当前研究未收集到足够的信息来生成完整的研究报告。建议：\n\n"
        "1. 扩大搜索范围\n"
        "2. 调整研究关键词\n"
        "3. 增加数据来源渠道\n\n"
        "---\n*注：信息不足，报告内容有限*"
    )
