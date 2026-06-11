"""Tests for review_node implementation (TDD).

Covers:
- High quality findings → passed
- Low quality findings → not passed, feedback provided
- Very low confidence → replan feedback
- Max retries (≥3) → forced pass
- Contradictory findings detected
- Missing sources flagged
- Pre-writer review (no report) evaluates findings+sources
- Post-writer review (with report) evaluates report
- Three-tier judgment logic boundaries
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from app.agents.reviewer import (
    REVIEWER_SYSTEM_PROMPT,
    ReviewOutput,
    review_node,
)
from app.agents.state import ResearchState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state(**overrides) -> dict:
    """Create a minimal valid state dict for testing."""
    base: dict = {
        "query": "AI教育市场分析",
        "sub_tasks": [],
        "sources": [],
        "findings": [],
        "quality_verdict": None,
        "report": "",
        "progress": [],
        "metadata": {},
        "retry_count": 0,
    }
    base.update(overrides)
    return base


def _mock_review_output(
    confidence: float = 0.8,
    citation_accuracy: float = 0.9,
    completeness: float = 0.8,
    consistency: float = 0.85,
    feedback: str = "质量良好",
    gaps_found: list[str] | None = None,
) -> MagicMock:
    """Create a mock LLM response that parses as ReviewOutput JSON."""
    output = ReviewOutput(
        confidence=confidence,
        citation_accuracy=citation_accuracy,
        completeness=completeness,
        consistency=consistency,
        feedback=feedback,
        gaps_found=gaps_found or [],
    )
    response = MagicMock()
    response.content = output.model_dump_json()
    return response


def _mock_llm_invoke(response_content: str) -> MagicMock:
    """Create a mock LLM whose invoke returns content string."""
    mock_llm = MagicMock()
    mock_resp = MagicMock()
    mock_resp.content = response_content
    mock_llm.invoke.return_value = mock_resp
    return mock_llm


# ---------------------------------------------------------------------------
# Three-tier judgment: proceed / regenerate / replan
# ---------------------------------------------------------------------------


class TestThreeTierJudgment:
    """Boundary tests for the confidence thresholds."""

    @patch("app.agents.reviewer.get_llm")
    def test_high_confidence_passed(self, mock_get_llm):
        """confidence >= 0.7 → passed=True."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.85,
                citation_accuracy=0.9,
                completeness=0.8,
                consistency=0.9,
                feedback="质量良好",
                gaps_found=[],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "F1", "sources_used": [1]}],
                sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
            )
        )

        assert result["quality_verdict"]["passed"] is True
        assert result["quality_verdict"]["confidence"] >= 0.7

    @patch("app.agents.reviewer.get_llm")
    def test_medium_confidence_not_passed(self, mock_get_llm):
        """0.4 <= confidence < 0.7 → passed=False, regenerate feedback."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.5,
                citation_accuracy=0.6,
                completeness=0.4,
                consistency=0.5,
                feedback="信息不够完整，需要补充市场数据",
                gaps_found=["市场数据不足"],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "部分发现", "sources_used": [1]}],
                sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
            )
        )

        assert result["quality_verdict"]["passed"] is False
        assert result["quality_verdict"]["feedback"] != ""
        assert "needs_revision_fields" in result["quality_verdict"]

    @patch("app.agents.reviewer.get_llm")
    def test_very_low_confidence_replan(self, mock_get_llm):
        """confidence < 0.4 → passed=False, feedback mentions replan."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.2,
                citation_accuracy=0.3,
                completeness=0.2,
                consistency=0.3,
                feedback="研究发现严重不足",
                gaps_found=["缺乏基础数据", "来源不可靠"],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "少量发现", "sources_used": []}],
                sources=[],
            )
        )

        assert result["quality_verdict"]["passed"] is False
        assert (
            "replan" in result["quality_verdict"]["feedback"].lower()
            or "重新规划" in result["quality_verdict"]["feedback"]
        )

    @patch("app.agents.reviewer.get_llm")
    def test_boundary_exactly_0_7_passed(self, mock_get_llm):
        """confidence == 0.7 → passed=True (boundary)."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.7,
                citation_accuracy=0.7,
                completeness=0.7,
                consistency=0.7,
                feedback="达到最低质量标准",
                gaps_found=[],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "F1", "sources_used": [1]}],
                sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
            )
        )

        assert result["quality_verdict"]["passed"] is True

    @patch("app.agents.reviewer.get_llm")
    def test_boundary_just_below_0_7_not_passed(self, mock_get_llm):
        """confidence == 0.69 → passed=False."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.69,
                citation_accuracy=0.7,
                completeness=0.6,
                consistency=0.7,
                feedback="略低于标准",
                gaps_found=["部分章节缺失"],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "F1", "sources_used": [1]}],
                sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
            )
        )

        assert result["quality_verdict"]["passed"] is False


# ---------------------------------------------------------------------------
# Max retries → forced pass
# ---------------------------------------------------------------------------


class TestMaxRetriesForcedPass:
    """After retry_count >= 3, quality_verdict.passed is forced True."""

    @patch("app.agents.reviewer.get_llm")
    def test_retry_count_3_forces_pass(self, mock_get_llm):
        """retry_count=3 → forced pass regardless of LLM judgment."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.3,
                citation_accuracy=0.3,
                completeness=0.2,
                consistency=0.3,
                feedback="质量较差",
                gaps_found=["大量缺失"],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "F1"}],
                sources=[],
                retry_count=3,
            )
        )

        assert result["quality_verdict"]["passed"] is True
        assert (
            "forced" in result["quality_verdict"]["feedback"].lower()
            or "强制" in result["quality_verdict"]["feedback"]
        )

    @patch("app.agents.reviewer.get_llm")
    def test_retry_count_5_forces_pass(self, mock_get_llm):
        """retry_count=5 (beyond 3) → still forced pass."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.1,
                citation_accuracy=0.1,
                completeness=0.1,
                consistency=0.1,
                feedback="严重不足",
                gaps_found=["所有方面"],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "F1"}],
                retry_count=5,
            )
        )

        assert result["quality_verdict"]["passed"] is True

    @patch("app.agents.reviewer.get_llm")
    def test_retry_count_increments(self, mock_get_llm):
        """retry_count increments by 1 each call."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.8,
                citation_accuracy=0.9,
                completeness=0.8,
                consistency=0.9,
                feedback="OK",
                gaps_found=[],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "F1"}],
                retry_count=1,
            )
        )

        assert result["retry_count"] == 2


# ---------------------------------------------------------------------------
# Quality dimensions
# ---------------------------------------------------------------------------


class TestQualityDimensions:
    """Test that specific quality issues are detected."""

    @patch("app.agents.reviewer.get_llm")
    def test_contradictory_findings_detected(self, mock_get_llm):
        """Contradictory findings → low consistency, not passed."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.4,
                citation_accuracy=0.7,
                completeness=0.6,
                consistency=0.2,
                feedback="发现矛盾：市场既增长又萎缩",
                gaps_found=["需要核实市场趋势数据"],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[
                    {"content": "AI教育市场增长迅速", "sources_used": [1]},
                    {"content": "AI教育市场持续萎缩", "sources_used": [2]},
                ],
                sources=[
                    {"url": "https://a.com", "title": "增长报告", "snippet": "增长"},
                    {"url": "https://b.com", "title": "萎缩报告", "snippet": "萎缩"},
                ],
            )
        )

        assert result["quality_verdict"]["passed"] is False
        assert (
            "consistency" in result["quality_verdict"].get("needs_revision_fields", [])
            or result["quality_verdict"]["confidence"] < 0.7
        )

    @patch("app.agents.reviewer.get_llm")
    def test_missing_sources_flagged(self, mock_get_llm):
        """Findings with no sources → gaps flagged."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.45,
                citation_accuracy=0.3,
                completeness=0.5,
                consistency=0.6,
                feedback="引用不完整，部分发现缺乏来源",
                gaps_found=["来源不足"],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[
                    {"content": "市场达千亿级", "sources_used": []},
                    {"content": "头部企业领先", "sources_used": []},
                ],
                sources=[],
            )
        )

        assert result["quality_verdict"]["passed"] is False
        # Verify feedback mentions source/citation issues
        verdict = result["quality_verdict"]
        assert verdict["feedback"] != ""


# ---------------------------------------------------------------------------
# Pre-writer vs post-writer review
# ---------------------------------------------------------------------------


class TestPrePostWriterReview:
    """Review works with or without an existing report."""

    @patch("app.agents.reviewer.get_llm")
    def test_pre_writer_no_report(self, mock_get_llm):
        """No report → reviews findings and sources."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.8,
                citation_accuracy=0.9,
                completeness=0.8,
                consistency=0.85,
                feedback="研究发现充分",
                gaps_found=[],
            ).model_dump_json()
        )

        state = _make_state(
            report="",
            findings=[{"content": "重要发现", "sources_used": [1]}],
            sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
        )
        result = review_node(state)

        assert result["quality_verdict"]["passed"] is True
        # Verify LLM was called
        mock_get_llm.assert_called_once_with("reviewer")

    @patch("app.agents.reviewer.get_llm")
    def test_post_writer_with_report(self, mock_get_llm):
        """Report exists → LLM prompt includes report text."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.9,
                citation_accuracy=0.95,
                completeness=0.9,
                consistency=0.9,
                feedback="报告质量优秀",
                gaps_found=[],
            ).model_dump_json()
        )

        state = _make_state(
            report="# 研究报告\n\n## 摘要\n重要内容",
            findings=[{"content": "重要发现", "sources_used": [1]}],
            sources=[{"url": "https://a.com", "title": "A", "snippet": "a"}],
        )
        result = review_node(state)

        assert result["quality_verdict"]["passed"] is True
        # Verify prompt contained the report
        call_args = mock_get_llm.return_value.invoke.call_args[0][0]
        user_msg = call_args[1]["content"]
        assert "研究报告" in user_msg


# ---------------------------------------------------------------------------
# Output structure
# ---------------------------------------------------------------------------


class TestOutputStructure:
    """Verify the returned dict has all required keys."""

    @patch("app.agents.reviewer.get_llm")
    def test_result_keys(self, mock_get_llm):
        """Result contains quality_verdict, retry_count, progress."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.8,
                citation_accuracy=0.9,
                completeness=0.8,
                consistency=0.85,
                feedback="OK",
                gaps_found=[],
            ).model_dump_json()
        )

        result = review_node(
            _make_state(
                findings=[{"content": "F1"}],
                retry_count=0,
            )
        )

        assert "quality_verdict" in result
        assert "retry_count" in result
        assert "progress" in result

    @patch("app.agents.reviewer.get_llm")
    def test_verdict_structure(self, mock_get_llm):
        """quality_verdict has passed, feedback, confidence, needs_revision_fields."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.8,
                citation_accuracy=0.9,
                completeness=0.8,
                consistency=0.85,
                feedback="OK",
                gaps_found=[],
            ).model_dump_json()
        )

        result = review_node(_make_state(findings=[{"content": "F1"}]))

        v = result["quality_verdict"]
        assert "passed" in v
        assert "feedback" in v
        assert "confidence" in v
        assert "needs_revision_fields" in v
        assert isinstance(v["passed"], bool)
        assert isinstance(v["feedback"], str)
        assert isinstance(v["confidence"], float)
        assert isinstance(v["needs_revision_fields"], list)

    @patch("app.agents.reviewer.get_llm")
    def test_progress_event(self, mock_get_llm):
        """Progress event has stage='reviewing'."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.8,
                citation_accuracy=0.9,
                completeness=0.8,
                consistency=0.85,
                feedback="OK",
                gaps_found=[],
            ).model_dump_json()
        )

        result = review_node(_make_state(findings=[{"content": "F1"}]))

        assert len(result["progress"]) == 1
        assert result["progress"][0]["stage"] == "reviewing"
        assert "timestamp" in result["progress"][0]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and error handling."""

    @patch("app.agents.reviewer.get_llm")
    def test_empty_findings_and_sources(self, mock_get_llm):
        """No findings, no sources → low confidence."""
        mock_get_llm.return_value = _mock_llm_invoke(
            ReviewOutput(
                confidence=0.2,
                citation_accuracy=0.0,
                completeness=0.0,
                consistency=0.5,
                feedback="无研究发现可供评审",
                gaps_found=["所有方面"],
            ).model_dump_json()
        )

        result = review_node(_make_state())

        assert result["quality_verdict"]["confidence"] < 0.4
        assert result["quality_verdict"]["passed"] is False

    @patch("app.agents.reviewer.get_llm")
    def test_llm_returns_malformed_json(self, mock_get_llm):
        """Malformed JSON from LLM → fallback with low confidence."""
        mock_get_llm.return_value = _mock_llm_invoke("not valid json {{{")

        result = review_node(
            _make_state(
                findings=[{"content": "F1"}],
            )
        )

        # Should still return a verdict (graceful fallback)
        assert "quality_verdict" in result
        assert result["quality_verdict"]["passed"] is False
        assert result["quality_verdict"]["confidence"] < 0.4

    @patch("app.agents.reviewer.get_llm")
    def test_llm_exception_handled(self, mock_get_llm):
        """LLM raises exception → graceful fallback."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("API timeout")
        mock_get_llm.return_value = mock_llm

        result = review_node(
            _make_state(
                findings=[{"content": "F1"}],
            )
        )

        assert "quality_verdict" in result
        assert result["quality_verdict"]["passed"] is False
