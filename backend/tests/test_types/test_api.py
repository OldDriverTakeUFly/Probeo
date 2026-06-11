"""Tests for API Pydantic types — TDD."""

import pytest
from datetime import datetime, timezone
from pydantic import ValidationError

from app.types.api import (
    ResearchRequest,
    ResearchResponse,
    ProgressEvent,
    SSEEvent,
)
from app.types.report import ResearchReport, ReportMetadata, ReportSection, Citation


def _make_report() -> ResearchReport:
    return ResearchReport(
        title="Test Report",
        executive_summary="Summary.",
        sections=[ReportSection(title="S1", content="Content", citations=[])],
        recommendations=["Do X"],
        citations=[
            Citation(index=1, source_id="s1", text="t", entailment_strength=0.8)
        ],
        confidence_score=0.7,
        metadata=ReportMetadata(
            token_usage=100, elapsed_seconds=5.0, source_count=2, cost_yuan=0.01
        ),
    )


# ---------------------------------------------------------------------------
# ResearchRequest
# ---------------------------------------------------------------------------
class TestResearchRequest:
    def test_valid_creation(self):
        req = ResearchRequest(query="What are the trends in the AI market for 2025?")
        assert len(req.query) >= 10

    def test_query_too_short(self):
        with pytest.raises(ValidationError):
            ResearchRequest(query="short")

    def test_query_at_min_length(self):
        req = ResearchRequest(query="0123456789")  # exactly 10
        assert len(req.query) == 10

    def test_query_too_long(self):
        with pytest.raises(ValidationError):
            ResearchRequest(query="x" * 5001)

    def test_query_at_max_length(self):
        req = ResearchRequest(query="x" * 5000)
        assert len(req.query) == 5000

    def test_json_roundtrip(self):
        req = ResearchRequest(query="This is a valid research query about AI trends.")
        req2 = ResearchRequest.model_validate_json(req.model_dump_json())
        assert req2 == req


# ---------------------------------------------------------------------------
# ResearchResponse
# ---------------------------------------------------------------------------
class TestResearchResponse:
    def test_valid_creation_without_report(self):
        resp = ResearchResponse(session_id="sess-1", status="started")
        assert resp.report is None

    def test_valid_creation_with_report(self):
        resp = ResearchResponse(
            session_id="sess-1", status="completed", report=_make_report()
        )
        assert resp.report is not None
        assert resp.report.title == "Test Report"

    def test_all_valid_statuses(self):
        for status in (
            "started",
            "searching",
            "analyzing",
            "reviewing",
            "writing",
            "completed",
            "failed",
        ):
            resp = ResearchResponse(session_id="s", status=status)
            assert resp.status == status

    def test_invalid_status(self):
        with pytest.raises(ValidationError):
            ResearchResponse(session_id="s", status="unknown")

    def test_json_roundtrip(self):
        resp = ResearchResponse(
            session_id="sess-1", status="completed", report=_make_report()
        )
        resp2 = ResearchResponse.model_validate_json(resp.model_dump_json())
        assert resp2.session_id == resp.session_id
        assert resp2.report is not None


# ---------------------------------------------------------------------------
# ProgressEvent
# ---------------------------------------------------------------------------
class TestProgressEvent:
    def test_valid_creation(self):
        pe = ProgressEvent(
            stage="searching",
            message="Searching for sources...",
            progress_pct=0.3,
            timestamp=datetime.now(timezone.utc),
        )
        assert pe.progress_pct == 0.3

    def test_progress_bounds(self):
        with pytest.raises(ValidationError):
            ProgressEvent(
                stage="s",
                message="m",
                progress_pct=1.5,
                timestamp=datetime.now(timezone.utc),
            )
        with pytest.raises(ValidationError):
            ProgressEvent(
                stage="s",
                message="m",
                progress_pct=-0.1,
                timestamp=datetime.now(timezone.utc),
            )

    def test_progress_at_boundaries(self):
        ProgressEvent(
            stage="s",
            message="m",
            progress_pct=0.0,
            timestamp=datetime.now(timezone.utc),
        )
        ProgressEvent(
            stage="s",
            message="m",
            progress_pct=1.0,
            timestamp=datetime.now(timezone.utc),
        )

    def test_json_roundtrip(self):
        pe = ProgressEvent(
            stage="writing",
            message="Writing report...",
            progress_pct=0.8,
            timestamp=datetime(2025, 6, 10, 12, 0, 0, tzinfo=timezone.utc),
        )
        pe2 = ProgressEvent.model_validate_json(pe.model_dump_json())
        assert pe2 == pe


# ---------------------------------------------------------------------------
# SSEEvent
# ---------------------------------------------------------------------------
class TestSSEEvent:
    def test_valid_creation(self):
        sse = SSEEvent(
            event="progress",
            data=ProgressEvent(
                stage="searching",
                message="Searching...",
                progress_pct=0.5,
                timestamp=datetime.now(timezone.utc),
            ),
        )
        assert sse.event == "progress"

    def test_json_roundtrip(self):
        sse = SSEEvent(
            event="progress",
            data=ProgressEvent(
                stage="done",
                message="Complete",
                progress_pct=1.0,
                timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
            ),
        )
        sse2 = SSEEvent.model_validate_json(sse.model_dump_json())
        assert sse2.event == sse.event
