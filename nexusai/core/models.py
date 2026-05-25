from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, HttpUrl, field_validator


class AgentRole(StrEnum):
    PLANNER = "planner"
    WEB_RETRIEVER = "web_retriever"
    DOCUMENT_RETRIEVER = "document_retriever"
    EVIDENCE_EXTRACTOR = "evidence_extractor"
    CRITIC = "critic"
    RANKER = "ranker"
    SUPERVISOR = "supervisor"
    REPORT_GENERATOR = "report_generator"


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=3)
    max_subqueries: int = Field(default=3, ge=1, le=8)
    max_iterations: int = Field(default=1, ge=1, le=5)
    include_documents: bool = True
    include_web: bool = True
    document_names: list[str] = Field(default_factory=list)
    chat_history: list[dict[str, str]] = Field(default_factory=list)

    @field_validator("document_names", "chat_history", mode="before")
    @classmethod
    def ensure_list(cls, v: Any) -> list[Any]:
        if v is None:
            return []
        if isinstance(v, list):
            return v
        return [v] if v else []


class Source(BaseModel):
    title: str
    url: str | None = None
    provider: str = "demo"
    published_at: datetime | None = None
    credibility: float = Field(default=0.65, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("url")
    @classmethod
    def normalize_empty_url(cls, value: str | None) -> str | None:
        return value or None


class RetrievedDocument(BaseModel):
    id: str
    subquery: str
    title: str
    content: str
    source: Source
    relevance: float = Field(default=0.5, ge=0.0, le=1.0)


class Claim(BaseModel):
    text: str
    source: Source
    confidence: float = Field(ge=0.0, le=1.0)
    support_count: int = Field(default=1, ge=1)
    contradictions: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class Critique(BaseModel):
    is_sufficient: bool
    confidence: float = Field(ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    refinement_queries: list[str] = Field(default_factory=list)


class RankedEvidence(BaseModel):
    claim: Claim
    score: float = Field(ge=0.0, le=1.0)
    rationale: str


class ResearchReport(BaseModel):
    answer: str
    claims: list[Claim]
    overall_confidence: float = Field(ge=0.0, le=1.0)
    sources: list[Source]
    methodology: list[str]
    limitations: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    iterations: int = 1


class ResearchState(BaseModel):
    request: ResearchRequest
    subqueries: list[str] = Field(default_factory=list)
    retrieved_documents: list[RetrievedDocument] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    critique: Critique | None = None
    ranked_evidence: list[RankedEvidence] = Field(default_factory=list)
    supervised_claims: list[Claim] = Field(default_factory=list)
    report: ResearchReport | None = None
    iteration: int = 1
    trace: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    app: str
    environment: str
