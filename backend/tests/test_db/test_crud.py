"""Tests for CRUD operations and Retrieval Ledger constraint."""

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.crud import (
    add_finding,
    add_ledger_entry,
    create_session,
    get_findings,
    get_ledger_entries,
    get_report,
    get_session,
    save_report,
    update_session_status,
    verify_citation_in_ledger,
)
from app.db.database import Base
from app.db.models import (
    Report,
    ResearchFinding,
    ResearchSession,
    RetrievalLedgerEntry,
)


@pytest.fixture
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def db(engine):
    with Session(engine) as session:
        yield session


# ── Session CRUD ──────────────────────────────────────────────


class TestSessionCRUD:
    def test_create_session(self, db):
        s = create_session(db, "What is quantum computing?")
        assert s.id is not None
        assert len(s.id) == 36  # UUID format
        assert s.query == "What is quantum computing?"
        assert s.status == "started"
        assert s.created_at is not None

    def test_get_session(self, db):
        created = create_session(db, "test")
        loaded = get_session(db, created.id)
        assert loaded is not None
        assert loaded.query == "test"

    def test_get_session_not_found(self, db):
        assert get_session(db, "nonexistent") is None

    def test_update_session_status(self, db):
        s = create_session(db, "q")
        updated = update_session_status(db, s.id, "researching")
        assert updated is not None
        assert updated.status == "researching"
        assert updated.updated_at is not None

    def test_update_session_status_not_found(self, db):
        assert update_session_status(db, "nope", "done") is None

    def test_session_status_transitions(self, db):
        s = create_session(db, "q")
        for status in ["researching", "analyzing", "writing", "completed"]:
            updated = update_session_status(db, s.id, status)
            assert updated.status == status


# ── Retrieval Ledger ──────────────────────────────────────────


class TestRetrievalLedger:
    def test_add_ledger_entry(self, db):
        s = create_session(db, "q")
        entry = add_ledger_entry(
            db,
            s.id,
            url="https://arxiv.org/paper",
            title="A Paper",
            snippet="Abstract of the paper",
            credibility_tier="high",
        )
        assert entry.id is not None
        assert entry.url == "https://arxiv.org/paper"
        assert entry.credibility_tier == "high"
        assert entry.retrieved_at is not None

    def test_get_ledger_entries_by_session(self, db):
        s1 = create_session(db, "q1")
        s2 = create_session(db, "q2")

        add_ledger_entry(db, s1.id, "https://a.com", "A", "s", "high")
        add_ledger_entry(db, s1.id, "https://b.com", "B", "s", "medium")
        add_ledger_entry(db, s2.id, "https://c.com", "C", "s", "low")

        entries_s1 = get_ledger_entries(db, s1.id)
        entries_s2 = get_ledger_entries(db, s2.id)

        assert len(entries_s1) == 2
        assert len(entries_s2) == 1
        assert entries_s1[0].url == "https://a.com"
        assert entries_s2[0].url == "https://c.com"

    def test_ledger_empty_for_new_session(self, db):
        s = create_session(db, "q")
        assert get_ledger_entries(db, s.id) == []

    def test_all_credibility_tiers(self, db):
        s = create_session(db, "q")
        for tier in ["high", "medium", "low"]:
            add_ledger_entry(db, s.id, f"https://{tier}.com", tier, "s", tier)

        entries = get_ledger_entries(db, s.id)
        tiers = {e.credibility_tier for e in entries}
        assert tiers == {"high", "medium", "low"}


# ── Citation Verification (Key Constraint) ───────────────────


class TestCitationVerification:
    def test_verify_existing_citation(self, db):
        s = create_session(db, "q")
        entry = add_ledger_entry(db, s.id, "https://real.com", "Real", "s", "high")
        assert verify_citation_in_ledger(db, s.id, entry.id) is True

    def test_verify_nonexistent_citation(self, db):
        s = create_session(db, "q")
        assert verify_citation_in_ledger(db, s.id, 9999) is False

    def test_citation_wrong_session(self, db):
        s1 = create_session(db, "q1")
        s2 = create_session(db, "q2")
        entry = add_ledger_entry(db, s1.id, "https://real.com", "Real", "s", "high")
        # Entry belongs to s1, so s2 should NOT see it
        assert verify_citation_in_ledger(db, s2.id, entry.id) is False

    def test_multiple_entries_independent(self, db):
        s = create_session(db, "q")
        e1 = add_ledger_entry(db, s.id, "https://1.com", "1", "s", "high")
        e2 = add_ledger_entry(db, s.id, "https://2.com", "2", "s", "medium")

        assert verify_citation_in_ledger(db, s.id, e1.id) is True
        assert verify_citation_in_ledger(db, s.id, e2.id) is True
        assert verify_citation_in_ledger(db, s.id, 9999) is False


# ── Findings ──────────────────────────────────────────────────


class TestFindings:
    def test_add_finding(self, db):
        s = create_session(db, "q")
        f = add_finding(
            db,
            s.id,
            sub_task_id="task-1",
            content="AI is transformative",
            source_ids=json.dumps([1, 2]),
            confidence=0.9,
        )
        assert f.id is not None
        assert f.sub_task_id == "task-1"
        assert f.confidence == 0.9

    def test_get_findings_by_session(self, db):
        s1 = create_session(db, "q1")
        s2 = create_session(db, "q2")

        add_finding(db, s1.id, "t1", "c1", "[]", 0.5)
        add_finding(db, s1.id, "t2", "c2", "[]", 0.7)
        add_finding(db, s2.id, "t3", "c3", "[]", 0.3)

        assert len(get_findings(db, s1.id)) == 2
        assert len(get_findings(db, s2.id)) == 1

    def test_finding_with_source_ids(self, db):
        s = create_session(db, "q")
        # Add ledger entries first
        e1 = add_ledger_entry(db, s.id, "https://a.com", "A", "s", "high")
        e2 = add_ledger_entry(db, s.id, "https://b.com", "B", "s", "medium")

        # Finding cites both sources
        f = add_finding(
            db,
            s.id,
            "task-1",
            "Combined finding",
            json.dumps([e1.id, e2.id]),
            0.85,
        )

        # Verify both citations exist in ledger
        sources = json.loads(f.source_ids)
        for sid in sources:
            assert verify_citation_in_ledger(db, s.id, sid) is True


# ── Reports ───────────────────────────────────────────────────


class TestReports:
    def test_save_report(self, db):
        s = create_session(db, "q")
        r = save_report(
            db,
            s.id,
            markdown="# Report\n\nContent here",
            confidence=0.88,
            tokens=5000,
            cost=0.25,
        )
        assert r.id is not None
        assert r.confidence_score == 0.88
        assert r.token_usage == 5000
        assert r.cost_yuan == 0.25
        assert r.created_at is not None

    def test_get_report(self, db):
        s = create_session(db, "q")
        save_report(db, s.id, "# R", 0.9, 1000, 0.1)
        r = get_report(db, s.id)
        assert r is not None
        assert r.confidence_score == 0.9

    def test_get_report_not_found(self, db):
        s = create_session(db, "q")
        assert get_report(db, s.id) is None

    def test_get_latest_report(self, db):
        """If multiple reports exist, get_report returns the latest."""
        s = create_session(db, "q")
        save_report(db, s.id, "# V1", 0.7, 100, 0.01)
        save_report(db, s.id, "# V2", 0.8, 200, 0.02)

        r = get_report(db, s.id)
        assert r is not None
        assert r.markdown_content == "# V2"
        assert r.confidence_score == 0.8

    def test_report_defaults(self, db):
        s = create_session(db, "q")
        r = save_report(db, s.id, "# R", 0.5, 0, 0.0)
        assert r.token_usage == 0
        assert r.cost_yuan == 0.0


# ── Full Workflow Integration ─────────────────────────────────


class TestFullWorkflow:
    def test_research_session_lifecycle(self, db):
        """End-to-end: create session → add sources → add findings → write report."""
        # 1. Create session
        session = create_session(db, "Impact of AI on healthcare")
        assert session.status == "started"

        # 2. Start researching
        update_session_status(db, session.id, "researching")

        # 3. Add sources to ledger
        src1 = add_ledger_entry(
            db,
            session.id,
            "https://nature.com/ai-health",
            "AI in Healthcare",
            "AI is transforming diagnostics",
            "high",
        )
        src2 = add_ledger_entry(
            db,
            session.id,
            "https://blog.example.com/opinion",
            "Opinion piece",
            "Some opinion",
            "low",
        )

        # 4. Verify citations
        assert verify_citation_in_ledger(db, session.id, src1.id) is True
        assert verify_citation_in_ledger(db, session.id, src2.id) is True
        assert verify_citation_in_ledger(db, session.id, 9999) is False

        # 5. Add findings
        update_session_status(db, session.id, "analyzing")
        finding = add_finding(
            db,
            session.id,
            "task-diagnostics",
            "AI improves diagnostic accuracy by 20%",
            json.dumps([src1.id]),
            0.92,
        )
        assert json.loads(finding.source_ids) == [src1.id]

        # 6. Write report
        update_session_status(db, session.id, "writing")
        report = save_report(
            db,
            session.id,
            "# AI in Healthcare\n\nAI is transformative.",
            0.88,
            5000,
            0.25,
        )
        assert report.confidence_score == 0.88

        # 7. Complete
        update_session_status(db, session.id, "completed")

        # 8. Verify full state
        loaded_session = get_session(db, session.id)
        assert loaded_session.status == "completed"
        assert len(get_ledger_entries(db, session.id)) == 2
        assert len(get_findings(db, session.id)) == 1
        assert get_report(db, session.id) is not None
