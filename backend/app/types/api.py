"""API request/response shared type definitions."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.types.report import ResearchReport


class ResearchRequest(BaseModel):
    """Client request to start a research session."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"query": "请分析2025年中国AI市场的投资机会和风险"}]
        }
    )

    query: str = Field(min_length=10, max_length=5000)


class ResearchResponse(BaseModel):
    """Response for a research session."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "session_id": "sess-abc123",
                    "status": "completed",
                    "report": None,
                }
            ]
        }
    )

    session_id: str
    status: Literal[
        "started",
        "searching",
        "analyzing",
        "reviewing",
        "writing",
        "completed",
        "failed",
    ]
    report: ResearchReport | None = None


class ProgressEvent(BaseModel):
    """A progress update event."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "stage": "searching",
                    "message": "正在搜索相关资料...",
                    "progress_pct": 0.3,
                    "timestamp": "2025-06-10T12:00:00Z",
                }
            ]
        }
    )

    stage: str
    message: str
    progress_pct: float = Field(ge=0.0, le=1.0)
    timestamp: datetime


class SSEEvent(BaseModel):
    """Server-Sent Event wrapper for progress updates."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "event": "progress",
                    "data": {
                        "stage": "searching",
                        "message": "Searching...",
                        "progress_pct": 0.3,
                        "timestamp": "2025-06-10T12:00:00Z",
                    },
                }
            ]
        }
    )

    event: str
    data: ProgressEvent
