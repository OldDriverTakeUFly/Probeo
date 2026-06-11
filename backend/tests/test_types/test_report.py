"""Tests for report Pydantic types — TDD."""

import pytest
from pydantic import ValidationError

from app.types.report import ReportSection, ReportMetadata, ResearchReport, Citation


def _make_citation(index: int = 1) -> Citation:
    return Citation(
        index=index, source_id="src-1", text="Cited text", entailment_strength=0.9
    )


def _make_section() -> ReportSection:
    return ReportSection(
        title="Market Overview", content="The market is growing.", citations=[1]
    )


def _make_metadata() -> ReportMetadata:
    return ReportMetadata(
        token_usage=1500,
        elapsed_seconds=12.5,
        source_count=5,
        cost_yuan=0.05,
    )


# ---------------------------------------------------------------------------
# ReportSection
# ---------------------------------------------------------------------------
class TestReportSection:
    def test_valid_creation(self):
        rs = _make_section()
        assert rs.title == "Market Overview"
        assert rs.citations == [1]

    def test_empty_citations(self):
        rs = ReportSection(title="Intro", content="Hello", citations=[])
        assert rs.citations == []

    def test_json_roundtrip(self):
        rs = _make_section()
        rs2 = ReportSection.model_validate_json(rs.model_dump_json())
        assert rs2 == rs


# ---------------------------------------------------------------------------
# ReportMetadata
# ---------------------------------------------------------------------------
class TestReportMetadata:
    def test_valid_creation(self):
        rm = _make_metadata()
        assert rm.token_usage == 1500
        assert rm.cost_yuan == 0.05

    def test_json_roundtrip(self):
        rm = _make_metadata()
        rm2 = ReportMetadata.model_validate_json(rm.model_dump_json())
        assert rm2 == rm


# ---------------------------------------------------------------------------
# ResearchReport
# ---------------------------------------------------------------------------
class TestResearchReport:
    def test_valid_creation(self):
        report = ResearchReport(
            title="AI Market Report",
            executive_summary="A summary of the AI market.",
            sections=[_make_section()],
            recommendations=["Invest in AI", "Watch trends"],
            citations=[_make_citation()],
            confidence_score=0.85,
            metadata=_make_metadata(),
        )
        assert report.title == "AI Market Report"
        assert len(report.recommendations) == 2

    def test_executive_summary_max_length(self):
        long_summary = "x" * 501
        with pytest.raises(ValidationError):
            ResearchReport(
                title="T",
                executive_summary=long_summary,
                sections=[],
                recommendations=[],
                citations=[],
                confidence_score=0.5,
                metadata=_make_metadata(),
            )

    def test_executive_summary_at_max_length(self):
        ResearchReport(
            title="T",
            executive_summary="x" * 500,
            sections=[],
            recommendations=[],
            citations=[],
            confidence_score=0.5,
            metadata=_make_metadata(),
        )

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            ResearchReport(
                title="T",
                executive_summary="s",
                sections=[],
                recommendations=[],
                citations=[],
                confidence_score=1.5,
                metadata=_make_metadata(),
            )
        with pytest.raises(ValidationError):
            ResearchReport(
                title="T",
                executive_summary="s",
                sections=[],
                recommendations=[],
                citations=[],
                confidence_score=-0.1,
                metadata=_make_metadata(),
            )

    def test_confidence_at_boundaries(self):
        ResearchReport(
            title="T",
            executive_summary="s",
            sections=[],
            recommendations=[],
            citations=[],
            confidence_score=0.0,
            metadata=_make_metadata(),
        )
        ResearchReport(
            title="T",
            executive_summary="s",
            sections=[],
            recommendations=[],
            citations=[],
            confidence_score=1.0,
            metadata=_make_metadata(),
        )

    def test_empty_lists(self):
        report = ResearchReport(
            title="T",
            executive_summary="s",
            sections=[],
            recommendations=[],
            citations=[],
            confidence_score=0.5,
            metadata=_make_metadata(),
        )
        assert report.sections == []
        assert report.recommendations == []
        assert report.citations == []

    def test_json_roundtrip(self):
        report = ResearchReport(
            title="AI Report",
            executive_summary="Summary text.",
            sections=[_make_section()],
            recommendations=["Rec 1"],
            citations=[_make_citation()],
            confidence_score=0.9,
            metadata=_make_metadata(),
        )
        json_str = report.model_dump_json()
        report2 = ResearchReport.model_validate_json(json_str)
        assert report2 == report
