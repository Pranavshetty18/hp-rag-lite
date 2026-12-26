"""Pydantic request/response schemas (structured output)."""

from enum import Enum

from pydantic import BaseModel, Field


class Role(str, Enum):
    clinician = "clinician"
    admin = "admin"
    patient = "patient"


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500, examples=["how do I reschedule my appointment"])
    role: Role
    top_k: int = Field(default=5, ge=1, le=20)


class ChunkResult(BaseModel):
    doc_id: str
    title: str
    citation: str
    score: float
    bm25_rank: int | None
    tfidf_rank: int | None
    text: str  # PII-redacted


class SearchResponse(BaseModel):
    query: str
    # Lexicon terms added to the query (app/lexicon.py) -- expansion is
    # transparent, never silent. Empty when no trigger term was present.
    expanded_terms: list[str] = []
    role: Role
    answer: str  # extractive, from the top chunk, PII-redacted
    results: list[ChunkResult]


class AuditVerifyResponse(BaseModel):
    valid: bool
    entries: int
