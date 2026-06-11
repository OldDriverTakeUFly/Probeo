"""Quality Review Agent: evaluates findings and report quality.

Provides a three-tier judgment system:
- confidence >= 0.7 → proceed (passed)
- 0.4 <= confidence < 0.7 → regenerate (not passed, specific feedback)
- confidence < 0.4 → replan (not passed, major revision needed)

After 3+ retry rounds, forces a pass to prevent infinite loops.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from app.agents.state import ResearchState
from app.llm.provider import get_llm

# ---------------------------------------------------------------------------
# Pydantic schema for structured LLM output
# ---------------------------------------------------------------------------


class ReviewOutput(BaseModel):
    """Structured output from the reviewer LLM."""

    confidence: float = Field(
        ge=0.0, le=1.0, description="Overall quality confidence 0.0–1.0"
    )
    citation_accuracy: float = Field(
        ge=0.0, le=1.0, description="Do citations match sources?"
    )
    completeness: float = Field(ge=0.0, le=1.0, description="Are there obvious gaps?")
    consistency: float = Field(
        ge=0.0, le=1.0, description="Do findings contradict each other?"
    )
    feedback: str = Field(description="Detailed quality feedback")
    gaps_found: list[str] = Field(
        default_factory=list, description="List of identified gaps"
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PASS_THRESHOLD = 0.7
REPLAN_THRESHOLD = 0.4
MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

REVIEWER_SYSTEM_PROMPT = (
    "你是一名严格的研究质量评审专家。你的任务是评估研究发现和报告的质量。\n"
    "\n"
    "评估维度：\n"
    "1. 引用准确性(citation_accuracy)：引用是否与来源内容匹配？\n"
    "2. 完整性(completeness)：是否存在明显的遗漏？\n"
    "3. 一致性(consistency)：各项发现是否相互矛盾？\n"
    "4. 总体置信度(confidence)：0.0-1.0，综合评估质量\n"
    "\n"
    "输出要求：严格按JSON格式输出，包含以下字段：\n"
    "- confidence: 浮点数 (0.0-1.0)\n"
    "- citation_accuracy: 浮点数 (0.0-1.0)\n"
    "- completeness: 浮点数 (0.0-1.0)\n"
    "- consistency: 浮点数 (0.0-1.0)\n"
    "- feedback: 详细的中文反馈\n"
    "- gaps_found: 发现的问题列表\n"
    "\n"
    "注意：只输出JSON，不要输出其他内容。"
)


# ---------------------------------------------------------------------------
# Helper: build review prompt
# ---------------------------------------------------------------------------


def _build_review_prompt(state: ResearchState) -> str:
    """Build the user prompt for the reviewer LLM."""
    query = state.get("query", "")
    findings = state.get("findings", [])
    sources = state.get("sources", [])
    report = state.get("report", "")

    parts: list[str] = []
    parts.append(f"## 原始问题\n{query}")

    # Source list
    if sources:
        source_lines: list[str] = []
        for i, src in enumerate(sources, 1):
            title = src.get("title", "无标题")
            url = src.get("url", "")
            snippet = src.get("snippet", "")
            source_lines.append(f"[{i}] {title} - {url}\n    {snippet}")
        parts.append(f"## 来源列表\n" + "\n".join(source_lines))
    else:
        parts.append("## 来源列表\n（无外部来源）")

    # Findings
    if findings:
        findings_lines: list[str] = []
        for i, f in enumerate(findings, 1):
            content = f.get("content", "")
            used = f.get("sources_used", [])
            findings_lines.append(f"[{i}] {content} (引用来源: {used})")
        parts.append(f"## 研究发现\n" + "\n".join(findings_lines))
    else:
        parts.append("## 研究发现\n（无研究发现）")

    # Report (if exists — post-writer review)
    if report:
        parts.append(f"## 生成的研究报告\n{report}")
        parts.append(
            "请评审以上研究报告的质量。重点检查：引用准确性、内容完整性、"
            "逻辑一致性。输出JSON格式的评审结果。"
        )
    else:
        parts.append(
            "请评审以上研究发现和来源的质量。重点检查：引用是否准确、"
            "发现是否完整、是否存在矛盾。输出JSON格式的评审结果。"
        )

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Helper: parse LLM response
# ---------------------------------------------------------------------------


def _parse_review_response(content: str) -> ReviewOutput | None:
    """Parse LLM response into ReviewOutput. Returns None on failure."""
    try:
        data = json.loads(content)
        return ReviewOutput(**data)
    except (json.JSONDecodeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Helper: determine needs_revision_fields
# ---------------------------------------------------------------------------


def _compute_needs_revision(review: ReviewOutput) -> list[str]:
    """Determine which fields need revision based on review scores."""
    fields: list[str] = []
    if review.citation_accuracy < PASS_THRESHOLD:
        fields.append("citation_accuracy")
    if review.completeness < PASS_THRESHOLD:
        fields.append("completeness")
    if review.consistency < PASS_THRESHOLD:
        fields.append("consistency")
    if review.gaps_found:
        for gap in review.gaps_found:
            if gap not in fields:
                fields.append(gap)
    return fields


# ---------------------------------------------------------------------------
# Helper: build feedback with tier info
# ---------------------------------------------------------------------------


def _build_feedback(review: ReviewOutput, tier: str) -> str:
    """Build feedback string with tier indication."""
    base = review.feedback
    if tier == "replan":
        base = f"[需要重新规划/Replan] {base}"
    elif tier == "regenerate":
        base = f"[需要补充完善] {base}"
    return base


# ---------------------------------------------------------------------------
# Main node
# ---------------------------------------------------------------------------


def review_node(state: ResearchState) -> dict:
    """Quality-gate: evaluate aggregated findings and/or report.

    Returns dict with:
    - quality_verdict: {passed, feedback, confidence, needs_revision_fields}
    - retry_count: incremented
    - progress: reviewing stage event
    """
    retry_count = state.get("retry_count", 0)

    # --- Call reviewer LLM ----------------------------------------------
    review: ReviewOutput | None = None
    try:
        llm = get_llm("reviewer")
        prompt = _build_review_prompt(state)
        response = llm.invoke(
            [
                {"role": "system", "content": REVIEWER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )
        review = _parse_review_response(response.content)
    except Exception:
        review = None

    # --- Fallback for parse/LLM failure ---------------------------------
    if review is None:
        verdict: dict[str, Any] = {
            "passed": False,
            "feedback": "[评审失败] LLM返回无法解析，建议重新规划/Replan",
            "confidence": 0.0,
            "needs_revision_fields": ["all"],
        }
        return {
            "quality_verdict": verdict,
            "retry_count": retry_count + 1,
            "progress": [
                {
                    "stage": "reviewing",
                    "message": "评审失败，需要重试",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            ],
        }

    # --- Three-tier judgment --------------------------------------------
    confidence = review.confidence

    if confidence >= PASS_THRESHOLD:
        tier = "proceed"
    elif confidence >= REPLAN_THRESHOLD:
        tier = "regenerate"
    else:
        tier = "replan"

    needs_revision = _compute_needs_revision(review)
    feedback = _build_feedback(review, tier)
    passed = tier == "proceed"

    # --- Force pass after max retries -----------------------------------
    if retry_count >= MAX_RETRIES:
        passed = True
        feedback = f"[强制通过/Forced pass after max retries] {feedback}"
        needs_revision = []

    verdict = {
        "passed": passed,
        "feedback": feedback,
        "confidence": confidence,
        "needs_revision_fields": needs_revision,
    }

    return {
        "quality_verdict": verdict,
        "retry_count": retry_count + 1,
        "progress": [
            {
                "stage": "reviewing",
                "message": f"质量评审完成 (置信度: {confidence:.2f})",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }
