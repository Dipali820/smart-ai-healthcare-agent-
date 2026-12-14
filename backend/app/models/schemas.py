"""Pydantic schemas for the public API and structured LLM outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------
# API schemas
# --------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """Incoming chat message."""

    message: str = Field(..., min_length=1, max_length=10000, description="User question.")
    conversation_id: str | None = Field(default=None, max_length=64)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank")
        return stripped


class SourceReference(BaseModel):
    """A citation pointing at a retrieved document chunk."""

    id: int = Field(..., description="Citation number used in the answer, e.g. [1].")
    document_id: str
    chunk_id: str
    title: str
    source: str
    publisher: str | None = None
    url: str | None = None
    page: int | None = None
    score: float
    excerpt: str


class SafetyInfo(BaseModel):
    """Result of the triage & safety assessment."""

    is_emergency: bool
    level: Literal["emergency", "urgent", "caution", "routine"]
    categories: list[str] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)


class ValidationInfo(BaseModel):
    """Summary of the response validation step."""

    status: Literal["passed", "revised", "filtered", "blocked", "skipped"]
    grounding_score: float | None = None
    unsupported_claims: list[str] = Field(default_factory=list)
    citation_errors: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    safety_violations: list[str] = Field(default_factory=list)
    revisions: int = 0


class AgentStep(BaseModel):
    """One executed node of the workflow."""

    agent: str
    status: Literal["completed", "failed", "skipped"]
    duration_ms: float
    detail: str | None = None


class ChatResponse(BaseModel):
    """Response returned by ``POST /api/chat``."""

    request_id: str
    response_type: Literal[
        "answer", "emergency", "refusal", "no_information", "out_of_scope", "greeting", "error"
    ]
    intent: str | None
    answer: str
    safety: SafetyInfo
    sources: list[SourceReference]
    validation: ValidationInfo
    agent_trace: list[AgentStep]
    disclaimer: str
    total_ms: float
    errors: list[str] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    """A document stored in the knowledge base."""

    document_id: str
    source: str
    title: str
    publisher: str | None = None
    url: str | None = None
    pages: int
    chunks: int
    ingested_at: str | None = None


class DocumentListResponse(BaseModel):
    """Response of ``GET /api/documents``."""

    documents: list[DocumentInfo]
    total_documents: int
    total_chunks: int


class IngestionItem(BaseModel):
    """Outcome of ingesting one file."""

    source: str
    document_id: str | None
    status: Literal["ingested", "updated", "duplicate", "empty", "failed"]
    pages: int = 0
    chunks: int = 0
    flagged_segments: int = 0
    duration_ms: float = 0.0
    embedding_ms: float = 0.0
    error: str | None = None


class IngestionResponse(BaseModel):
    """Response of ``POST /api/documents/ingest``."""

    results: list[IngestionItem]


class DeleteResponse(BaseModel):
    """Response of ``DELETE /api/documents/{document_id}``."""

    document_id: str
    deleted_chunks: int


class HealthResponse(BaseModel):
    """Response of ``GET /health``."""

    status: Literal["ok", "degraded"]
    version: str
    llm_provider: str
    llm_configured: bool
    embedding_model: str
    embedding_device: str | None
    vector_store: dict[str, int | str]
    resources: dict[str, float]


class ErrorResponse(BaseModel):
    """Standard error envelope."""

    detail: str
    request_id: str | None = None


# --------------------------------------------------------------------------
# Structured LLM outputs
# --------------------------------------------------------------------------


class ResearchPlan(BaseModel):
    """Output of the Medical Research Agent."""

    topics: list[str] = Field(default_factory=list, description="Healthcare topics involved (max 5).")
    search_queries: list[str] = Field(
        ..., min_length=1, description="1-3 focused semantic search queries for the knowledge base."
    )
    information_needed: str = Field(..., description="One sentence describing what information is needed.")


class AnalysisOutput(BaseModel):
    """Output of the Medical Analysis Agent."""

    answer: str = Field(
        ...,
        description="Plain-language answer. Every factual sentence ends with citations like [1] or [1][2].",
    )
    key_points: list[str] = Field(default_factory=list, description="Up to 5 short key points, each cited.")
    insufficient_information: bool = Field(
        False, description="True when the sources do not contain the information needed."
    )
    confidence: Literal["high", "medium", "low"] = "medium"


class LLMValidationOutput(BaseModel):
    """Optional LLM-based validation verdict."""

    unsupported_statements: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    unsafe_content: list[str] = Field(default_factory=list)
