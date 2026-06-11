"""Tests for research Pydantic types — TDD."""

import pytest
from datetime import datetime, timezone
from pydantic import ValidationError

from app.types.research import (
    SubTask,
    Source,
    Finding,
    QualityVerdict,
    Citation,
)


# ---------------------------------------------------------------------------
# SubTask
# ---------------------------------------------------------------------------
class TestSubTask:
    def test_valid_creation(self):
        st = SubTask(
            id="st-1",
            query="AI market trends",
            focus_area="market size",
            search_queries=["AI market size 2025", "AI industry growth"],
            priority=3,
        )
        assert st.id == "st-1"
        assert st.priority == 3
        assert len(st.search_queries) == 2

    def test_priority_bounds_low(self):
        with pytest.raises(ValidationError):
            SubTask(
                id="st-1",
                query="q",
                focus_area="f",
                search_queries=[],
                priority=0,
            )

    def test_priority_bounds_high(self):
        with pytest.raises(ValidationError):
            SubTask(
                id="st-1",
                query="q",
                focus_area="f",
                search_queries=[],
                priority=6,
            )

    def test_priority_at_boundaries(self):
        SubTask(id="a", query="q", focus_area="f", search_queries=[], priority=1)
        SubTask(id="a", query="q", focus_area="f", search_queries=[], priority=5)

    def test_empty_search_queries(self):
        st = SubTask(id="a", query="q", focus_area="f", search_queries=[], priority=1)
        assert st.search_queries == []

    def test_json_roundtrip(self):
        st = SubTask(
            id="st-1",
            query="test query",
            focus_area="focus",
            search_queries=["sq1"],
            priority=2,
        )
        json_str = st.model_dump_json()
        st2 = SubTask.model_validate_json(json_str)
        assert st2 == st


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------
class TestSource:
    def test_valid_creation(self):
        s = Source(
            id="src-1",
            url="https://example.com/article",
            title="Test Article",
            snippet="A short snippet.",
            credibility_tier="high",
            retrieved_at=datetime.now(timezone.utc),
        )
        assert s.credibility_tier == "high"

    def test_all_tiers(self):
        for tier in ("high", "medium", "low"):
            s = Source(
                id="s",
                url="https://example.com",
                title="t",
                snippet="sn",
                credibility_tier=tier,
                retrieved_at=datetime.now(timezone.utc),
            )
            assert s.credibility_tier == tier

    def test_invalid_tier(self):
        with pytest.raises(ValidationError):
            Source(
                id="s",
                url="https://example.com",
                title="t",
                snippet="sn",
                credibility_tier="unknown",
                retrieved_at=datetime.now(timezone.utc),
            )

    def test_invalid_url(self):
        with pytest.raises(ValidationError):
            Source(
                id="s",
                url="not-a-url",
                title="t",
                snippet="sn",
                credibility_tier="high",
                retrieved_at=datetime.now(timezone.utc),
            )

    def test_json_roundtrip(self):
        s = Source(
            id="src-1",
            url="https://example.com",
            title="Title",
            snippet="Snippet",
            credibility_tier="medium",
            retrieved_at=datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        )
        s2 = Source.model_validate_json(s.model_dump_json())
        assert s2 == s


# ---------------------------------------------------------------------------
# Finding
# ---------------------------------------------------------------------------
class TestFinding:
    def test_valid_creation(self):
        f = Finding(
            sub_task_id="st-1",
            content="Some finding content.",
            sources_used=["src-1", "src-2"],
            confidence=0.85,
        )
        assert f.confidence == 0.85

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            Finding(
                sub_task_id="st-1",
                content="c",
                sources_used=[],
                confidence=1.5,
            )
        with pytest.raises(ValidationError):
            Finding(
                sub_task_id="st-1",
                content="c",
                sources_used=[],
                confidence=-0.1,
            )

    def test_confidence_at_boundaries(self):
        Finding(sub_task_id="a", content="c", sources_used=[], confidence=0.0)
        Finding(sub_task_id="a", content="c", sources_used=[], confidence=1.0)

    def test_empty_sources(self):
        f = Finding(sub_task_id="a", content="c", sources_used=[], confidence=0.5)
        assert f.sources_used == []

    def test_json_roundtrip(self):
        f = Finding(
            sub_task_id="st-1",
            content="content",
            sources_used=["src-1"],
            confidence=0.7,
        )
        f2 = Finding.model_validate_json(f.model_dump_json())
        assert f2 == f


# ---------------------------------------------------------------------------
# QualityVerdict
# ---------------------------------------------------------------------------
class TestQualityVerdict:
    def test_passing_verdict(self):
        qv = QualityVerdict(
            passed=True,
            feedback="Looks good",
            confidence=0.95,
            needs_revision_fields=[],
        )
        assert qv.passed is True

    def test_failing_verdict(self):
        qv = QualityVerdict(
            passed=False,
            feedback="Missing depth",
            confidence=0.4,
            needs_revision_fields=["content", "sources"],
        )
        assert len(qv.needs_revision_fields) == 2

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            QualityVerdict(
                passed=True, feedback="f", confidence=2.0, needs_revision_fields=[]
            )

    def test_json_roundtrip(self):
        qv = QualityVerdict(
            passed=False,
            feedback="fix it",
            confidence=0.3,
            needs_revision_fields=["content"],
        )
        qv2 = QualityVerdict.model_validate_json(qv.model_dump_json())
        assert qv2 == qv


# ---------------------------------------------------------------------------
# Citation
# ---------------------------------------------------------------------------
class TestCitation:
    def test_valid_creation(self):
        c = Citation(
            index=1, source_id="src-1", text="Some cited text", entailment_strength=0.9
        )
        assert c.index == 1

    def test_index_must_be_positive(self):
        with pytest.raises(ValidationError):
            Citation(index=0, source_id="src-1", text="t", entailment_strength=0.5)
        with pytest.raises(ValidationError):
            Citation(index=-1, source_id="src-1", text="t", entailment_strength=0.5)

    def test_entailment_bounds(self):
        with pytest.raises(ValidationError):
            Citation(index=1, source_id="s", text="t", entailment_strength=1.5)
        with pytest.raises(ValidationError):
            Citation(index=1, source_id="s", text="t", entailment_strength=-0.1)

    def test_entailment_at_boundaries(self):
        Citation(index=1, source_id="s", text="t", entailment_strength=0.0)
        Citation(index=1, source_id="s", text="t", entailment_strength=1.0)

    def test_json_roundtrip(self):
        c = Citation(index=5, source_id="src-5", text="text", entailment_strength=0.75)
        c2 = Citation.model_validate_json(c.model_dump_json())
        assert c2 == c
