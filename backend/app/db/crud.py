"""CRUD operations for the research agent database."""

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    Report,
    ResearchFinding,
    ResearchSession,
    RetrievalLedgerEntry,
)


def create_session(db: Session, query: str) -> ResearchSession:
    """Create a new research session."""
    import uuid

    session = ResearchSession(id=str(uuid.uuid4()), query=query)
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def get_session(db: Session, session_id: str) -> ResearchSession | None:
    """Get a research session by ID."""
    return db.get(ResearchSession, session_id)


def update_session_status(
    db: Session, session_id: str, status: str
) -> ResearchSession | None:
    """Update the status of a research session."""
    session = db.get(ResearchSession, session_id)
    if session is None:
        return None
    session.status = status
    session.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(session)
    return session


def add_ledger_entry(
    db: Session,
    session_id: str,
    url: str,
    title: str,
    snippet: str,
    credibility_tier: str,
) -> RetrievalLedgerEntry:
    """Add a source entry to the Retrieval Ledger for a session."""
    entry = RetrievalLedgerEntry(
        session_id=session_id,
        url=url,
        title=title,
        snippet=snippet,
        credibility_tier=credibility_tier,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def get_ledger_entries(db: Session, session_id: str) -> list[RetrievalLedgerEntry]:
    """Get all ledger entries for a session."""
    stmt = (
        select(RetrievalLedgerEntry)
        .where(RetrievalLedgerEntry.session_id == session_id)
        .order_by(RetrievalLedgerEntry.id)
    )
    return list(db.scalars(stmt).all())


def add_finding(
    db: Session,
    session_id: str,
    sub_task_id: str,
    content: str,
    source_ids: str,
    confidence: float,
) -> ResearchFinding:
    """Add a research finding linked to a session."""
    finding = ResearchFinding(
        session_id=session_id,
        sub_task_id=sub_task_id,
        content=content,
        source_ids=source_ids,
        confidence=confidence,
    )
    db.add(finding)
    db.commit()
    db.refresh(finding)
    return finding


def get_findings(db: Session, session_id: str) -> list[ResearchFinding]:
    """Get all findings for a session."""
    stmt = (
        select(ResearchFinding)
        .where(ResearchFinding.session_id == session_id)
        .order_by(ResearchFinding.id)
    )
    return list(db.scalars(stmt).all())


def save_report(
    db: Session,
    session_id: str,
    markdown: str,
    confidence: float,
    tokens: int,
    cost: float,
) -> Report:
    """Save a final research report."""
    report = Report(
        session_id=session_id,
        markdown_content=markdown,
        confidence_score=confidence,
        token_usage=tokens,
        cost_yuan=cost,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


def get_report(db: Session, session_id: str) -> Report | None:
    """Get the report for a session (returns latest if multiple exist)."""
    stmt = (
        select(Report)
        .where(Report.session_id == session_id)
        .order_by(Report.id.desc())
        .limit(1)
    )
    return db.scalars(stmt).first()


def verify_citation_in_ledger(db: Session, session_id: str, source_id: int) -> bool:
    """Verify that a source citation exists in the Retrieval Ledger.

    This is the key constraint enforcement: a Writer Agent can only cite
    sources that have been formally recorded in the Ledger.
    """
    stmt = select(RetrievalLedgerEntry).where(
        RetrievalLedgerEntry.session_id == session_id,
        RetrievalLedgerEntry.id == source_id,
    )
    return db.scalars(stmt).first() is not None
