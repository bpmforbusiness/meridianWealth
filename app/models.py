"""Pydantic v2 data models for routing, retrieval, SQL, traces, and evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    route: Literal["docs", "sql", "both", "clarify"]
    reason: str = Field(..., description="Short explanation for the chosen route.")


class Citation(BaseModel):
    source_file: str
    page: int
    doc_type: str = ""
    section: str = ""
    effective_date: str = ""
    snippet: str = ""
    score: float = 0.0


class DocChunk(BaseModel):
    chunk_id: str
    text: str
    source_file: str
    page: int
    doc_type: str = ""
    section: str = ""
    effective_date: str = ""
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0

    def to_citation(self) -> Citation:
        snippet = self.text.strip().replace("\n", " ")
        if len(snippet) > 260:
            snippet = snippet[:257] + "..."
        return Citation(
            source_file=self.source_file,
            page=self.page,
            doc_type=self.doc_type,
            section=self.section,
            effective_date=self.effective_date,
            snippet=snippet,
            score=round(self.rerank_score, 4),
        )


class SQLGeneration(BaseModel):
    sql: str = Field(..., description="Read-only SQLite SELECT query.")
    explanation: str = Field(default="", description="Brief explanation of query logic.")


class TraceStep(BaseModel):
    node: str
    latency_ms: float
    detail: str = ""


class ActionProposal(BaseModel):
    action_type: str
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class AssistantResponse(BaseModel):
    answer: str
    route: str
    route_reason: str = ""
    citations: list[Citation] = Field(default_factory=list)
    sql_query: str | None = None
    sql_result: list[dict[str, Any]] = Field(default_factory=list)
    sql_error: str | None = None
    trace: list[TraceStep] = Field(default_factory=list)
    interrupted: bool = False
    pending_action: ActionProposal | None = None
