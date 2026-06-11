"""Report-related shared type definitions."""

from pydantic import BaseModel, ConfigDict, Field

from app.types.research import Citation


class ReportSection(BaseModel):
    """A section within a research report."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "title": "市场概述",
                    "content": "2024年中国AI市场规模达到...",
                    "citations": [1, 3],
                }
            ]
        }
    )

    title: str
    content: str
    citations: list[int]


class ReportMetadata(BaseModel):
    """Metadata about report generation."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "token_usage": 15000,
                    "elapsed_seconds": 45.2,
                    "source_count": 12,
                    "cost_yuan": 0.35,
                }
            ]
        }
    )

    token_usage: int
    elapsed_seconds: float
    source_count: int
    cost_yuan: float


class ResearchReport(BaseModel):
    """Complete research report."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "title": "中国AI市场研究报告",
                    "executive_summary": "2024年中国AI市场快速增长...",
                    "sections": [
                        {
                            "title": "市场概述",
                            "content": "市场规模达...",
                            "citations": [1],
                        }
                    ],
                    "recommendations": ["关注大模型赛道", "布局AI基础设施"],
                    "citations": [
                        {
                            "index": 1,
                            "source_id": "src-1",
                            "text": "AI market reached $500B",
                            "entailment_strength": 0.9,
                        }
                    ],
                    "confidence_score": 0.85,
                    "metadata": {
                        "token_usage": 15000,
                        "elapsed_seconds": 45.2,
                        "source_count": 12,
                        "cost_yuan": 0.35,
                    },
                }
            ]
        }
    )

    title: str
    executive_summary: str = Field(max_length=500)
    sections: list[ReportSection]
    recommendations: list[str]
    citations: list[Citation]
    confidence_score: float = Field(ge=0.0, le=1.0)
    metadata: ReportMetadata
