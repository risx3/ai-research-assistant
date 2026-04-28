"""Pydantic models for all pipeline inputs and outputs."""

from datetime import datetime

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A single source reference with its excerpt and relevance score."""

    source: str
    url: str | None = None
    excerpt: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class ResearchNote(BaseModel):
    """Synthesized research output for one sub-query, backed by citations."""

    topic: str
    content: str
    citations: list[Citation] = []
    key_points: list[str] = []
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class QueryPlan(BaseModel):
    """Structured decomposition of a research question produced by the Query Planner."""

    original_query: str
    sub_queries: list[str]
    search_keywords: list[str]
    reasoning: str


class CritiqueResult(BaseModel):
    """Evaluation of the overall research produced by the Critic agent."""

    strengths: list[str]
    weaknesses: list[str]
    missing_aspects: list[str]
    confidence_score: float = Field(ge=0.0, le=1.0)
    recommendation: str


class ResearchReport(BaseModel):
    """Full research report aggregating all agent outputs."""

    query: str
    query_plan: QueryPlan
    notes: list[ResearchNote]
    summary: str
    critique: CritiqueResult
    generated_at: datetime = Field(default_factory=datetime.now)

    def all_citations(self) -> list[Citation]:
        """Return deduplicated citations across all research notes, preserving order."""
        seen: set[str] = set()
        unique: list[Citation] = []
        for note in self.notes:
            for c in note.citations:
                if c.source not in seen:
                    seen.add(c.source)
                    unique.append(c)
        return unique
