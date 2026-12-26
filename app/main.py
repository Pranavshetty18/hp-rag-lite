"""FastAPI app: policy-before-search hybrid retrieval with redaction + audit.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import json
import os
from pathlib import Path

from fastapi import FastAPI

from app.audit import AuditLog
from app.lexicon import lexicon_as_dict
from app.redaction import redact
from app.retrieval import Document, HybridRetriever
from app.schemas import AuditVerifyResponse, ChunkResult, SearchRequest, SearchResponse

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = Path(os.environ.get("HP_RAG_CORPUS", BASE_DIR / "data" / "corpus.json"))


def load_retriever(path: Path = CORPUS_PATH) -> HybridRetriever:
    raw = json.loads(path.read_text())
    return HybridRetriever([Document(**doc) for doc in raw["documents"]])


app = FastAPI(title="HP-RAG Lite", description="Privacy-aware hybrid retrieval (synthetic data only).")
retriever = load_retriever()
audit_log = AuditLog()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": len(retriever.documents), "audit_entries": len(audit_log.entries)}


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    # Policy filtering happens inside retriever.search, before any scoring.
    results = retriever.search(request.query, role=request.role.value, top_k=request.top_k)
    chunks = [
        ChunkResult(
            doc_id=r.document.id,
            title=r.document.title,
            citation=f"[{r.document.id}] {r.document.title}",
            score=r.score,
            bm25_rank=r.bm25_rank,
            tfidf_rank=r.tfidf_rank,
            text=redact(r.document.text),
        )
        for r in results
    ]
    answer = chunks[0].text if chunks else "No documents you are authorised to see match this query."
    audit_log.append(
        "search",
        {
            "role": request.role.value,
            "query": redact(request.query),
            "returned_doc_ids": [c.doc_id for c in chunks],
        },
    )
    return SearchResponse(
        query=request.query,
        expanded_terms=retriever.expanded_query_terms(request.query),
        role=request.role,
        answer=answer,
        results=chunks,
    )


@app.get("/lexicon")
def lexicon() -> dict:
    """The full expansion lexicon -- every synonym/code-switch mapping."""
    return lexicon_as_dict()


@app.get("/audit/verify", response_model=AuditVerifyResponse)
def audit_verify() -> AuditVerifyResponse:
    return AuditVerifyResponse(valid=audit_log.verify(), entries=len(audit_log.entries))
