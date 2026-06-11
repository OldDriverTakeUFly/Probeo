"""Research API routes — wired to the real LangGraph pipeline."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agents.pipeline import pipeline

router = APIRouter(tags=["research"])


class ResearchRequest(BaseModel):
    query: str = Field(
        ..., min_length=10, max_length=5000, description="Research query text"
    )


class ResearchResponse(BaseModel):
    session_id: str
    status: str


@router.post("/research", response_model=ResearchResponse)
async def create_research(req: ResearchRequest) -> ResearchResponse:
    session_id = await pipeline.start_research(req.query)
    return ResearchResponse(session_id=session_id, status="started")


@router.get("/research/{session_id}")
async def get_research(session_id: str) -> dict[str, Any]:
    result = await pipeline.get_result(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return result


async def _event_generator(session_id: str) -> Any:
    async for event in pipeline.get_progress(session_id):
        yield event
        await asyncio.sleep(0)


@router.get("/research/{session_id}/stream")
async def stream_research(session_id: str) -> StreamingResponse:
    result = await pipeline.get_result(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return StreamingResponse(
        _event_generator(session_id),
        media_type="text/event-stream",
    )
