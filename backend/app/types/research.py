"""Research-related shared type definitions."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class SubTask(BaseModel):
    """A decomposed research sub-task."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "st-1",
                    "query": "AI market size in China",
                    "focus_area": "market sizing",
                    "search_queries": [
                        "中国AI市场规模 2025",
                        "AI industry revenue China",
                    ],
                    "priority": 3,
                }
            ]
        }
    )

    id: str
    query: str
    focus_area: str
    search_queries: list[str]
    priority: int = Field(ge=1, le=5)


class Source(BaseModel):
    """A retrieved information source."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "src-1",
                    "url": "https://example.com/ai-report",
                    "title": "AI Market Report 2025",
                    "snippet": "The global AI market is projected to reach $500B...",
                    "credibility_tier": "high",
                    "retrieved_at": "2025-06-10T12:00:00Z",
                }
            ]
        }
    )

    id: str
    url: HttpUrl
    title: str
    snippet: str
    credibility_tier: Literal["high", "medium", "low"]
    retrieved_at: datetime


class Finding(BaseModel):
    """A research finding from a sub-task."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "sub_task_id": "st-1",
                    "content": "The AI market in China grew 40% YoY in 2024.",
                    "sources_used": ["src-1", "src-3"],
                    "confidence": 0.85,
                }
            ]
        }
    )

    sub_task_id: str
    content: str
    sources_used: list[str]
    confidence: float = Field(ge=0.0, le=1.0)


class QualityVerdict(BaseModel):
    """Quality gate verdict for a research finding."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "passed": True,
                    "feedback": "Finding is well-supported by sources.",
                    "confidence": 0.92,
                    "needs_revision_fields": [],
                }
            ]
        }
    )

    passed: bool
    feedback: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_revision_fields: list[str]


class Citation(BaseModel):
    """A citation linking report text to a source."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "index": 1,
                    "source_id": "src-1",
                    "text": "AI market reached $500B in 2024",
                    "entailment_strength": 0.9,
                }
            ]
        }
    )

    index: int = Field(ge=1)
    source_id: str
    text: str
    entailment_strength: float = Field(ge=0.0, le=1.0)
