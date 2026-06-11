"""Tests for ORM models — table creation and relationships."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.database import Base
from app.db.models import (
    Report,
    ResearchFinding,
    ResearchSession,
    RetrievalLedgerEntry,
)


@pytest.fixture
def engine():
    """In-memory SQLite engine with FK support."""
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def db(engine):
    """Yield a session bound to the in-memory engine."""
    with Session(engine) as session:
        yield session


class TestTableCreation:
    def test_tables_exist(self, engine):
        """All four tables should be created."""
        names = set(Base.metadata.tables.keys())
        expected = {
            "research_sessions",
            "retrieval_ledger_entries",
            "research_findings",
            "reports",
        }
        assert expected.issubset(names)


class TestResearchSession:
    def test_create_session(self, db):
        s = ResearchSession(id="test-1", query="What is AI?")
        db.add(s)
        db.commit()
        loaded = db.get(ResearchSession, "test-1")
        assert loaded is not None
        assert loaded.query == "What is AI?"
        assert loaded.status == "started"
        assert loaded.created_at is not None

    def test_session_default_status(self, db):
        s = ResearchSession(id="test-2", query="hello")
        db.add(s)
        db.commit()
        assert db.get(ResearchSession, "test-2").status == "started"


class TestRetrievalLedgerEntry:
    def test_create_ledger_entry(self, db):
        session = ResearchSession(id="s1", query="test query")
        db.add(session)
        db.commit()

        entry = RetrievalLedgerEntry(
            session_id="s1",
            url="https://example.com",
            title="Example",
            snippet="A snippet",
            credibility_tier="high",
        )
        db.add(entry)
        db.commit()

        loaded = db.scalars(
            __import__("sqlalchemy").select(RetrievalLedgerEntry)
        ).first()
        assert loaded is not None
        assert loaded.url == "https://example.com"
        assert loaded.credibility_tier == "high"

    def test_entries_by_session(self, db):
        session = ResearchSession(id="s2", query="q")
        db.add(session)
        db.commit()

        for i in range(3):
            db.add(
                RetrievalLedgerEntry(
                    session_id="s2",
                    url=f"https://ex.com/{i}",
                    title=f"Title {i}",
                    snippet=f"Snippet {i}",
                    credibility_tier="medium",
                )
            )
        db.commit()

        assert len(session.ledger_entries) == 3


class TestResearchFinding:
    def test_create_finding(self, db):
        session = ResearchSession(id="s3", query="q")
        db.add(session)
        db.commit()

        import json

        finding = ResearchFinding(
            session_id="s3",
            sub_task_id="task-1",
            content="Found something",
            source_ids=json.dumps([1, 2]),
            confidence=0.85,
        )
        db.add(finding)
        db.commit()

        loaded = db.scalars(__import__("sqlalchemy").select(ResearchFinding)).first()
        assert loaded is not None
        assert loaded.confidence == 0.85
        assert json.loads(loaded.source_ids) == [1, 2]


class TestReport:
    def test_create_report(self, db):
        session = ResearchSession(id="s4", query="q")
        db.add(session)
        db.commit()

        report = Report(
            session_id="s4",
            markdown_content="# Report\nContent",
            confidence_score=0.9,
            token_usage=1000,
            cost_yuan=0.05,
        )
        db.add(report)
        db.commit()

        loaded = db.scalars(__import__("sqlalchemy").select(Report)).first()
        assert loaded is not None
        assert loaded.markdown_content.startswith("# Report")
        assert loaded.token_usage == 1000
        assert loaded.cost_yuan == 0.05

    def test_report_defaults(self, db):
        session = ResearchSession(id="s5", query="q")
        db.add(session)
        db.commit()

        report = Report(
            session_id="s5",
            markdown_content="",
            confidence_score=0.5,
        )
        db.add(report)
        db.commit()

        loaded = db.scalars(__import__("sqlalchemy").select(Report)).first()
        assert loaded.token_usage == 0
        assert loaded.cost_yuan == 0.0


class TestRelationships:
    def test_cascade_delete(self, db):
        """Deleting a session should cascade to all related records."""
        session = ResearchSession(id="s6", query="q")
        db.add(session)
        db.commit()

        db.add(
            RetrievalLedgerEntry(
                session_id="s6",
                url="https://a.com",
                title="A",
                snippet="s",
                credibility_tier="high",
            )
        )
        db.add(
            ResearchFinding(
                session_id="s6",
                sub_task_id="t1",
                content="c",
                source_ids="[]",
                confidence=0.5,
            )
        )
        db.add(
            Report(
                session_id="s6",
                markdown_content="",
                confidence_score=0.5,
            )
        )
        db.commit()

        db.delete(session)
        db.commit()

        from sqlalchemy import select

        assert (
            db.scalars(
                select(RetrievalLedgerEntry).where(
                    RetrievalLedgerEntry.session_id == "s6"
                )
            ).first()
            is None
        )
        assert (
            db.scalars(
                select(ResearchFinding).where(ResearchFinding.session_id == "s6")
            ).first()
            is None
        )
        assert (
            db.scalars(select(Report).where(Report.session_id == "s6")).first() is None
        )
