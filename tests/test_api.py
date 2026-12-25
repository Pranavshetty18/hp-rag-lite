"""Tests for HP-RAG Lite. Run: python -m pytest -q"""

import pytest
from fastapi.testclient import TestClient

from app.audit import AuditLog
from app.main import app, audit_log
from app.redaction import redact

client = TestClient(app)


def search(query: str, role: str, top_k: int = 5) -> dict:
    response = client.post("/search", json={"query": query, "role": role, "top_k": top_k})
    assert response.status_code == 200, response.text
    return response.json()


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["documents"] >= 15


def test_access_policy_prevents_cross_role_leakage():
    # Salary bands are admin-only. A patient (or clinician) searching for
    # exactly that must never receive the document, its title, or its content.
    for role in ("patient", "clinician"):
        body = search("salary band senior physiotherapists lakh per annum", role, top_k=20)
        returned_ids = [r["doc_id"] for r in body["results"]]
        assert "doc-salary-bands" not in returned_ids
        assert "salary" not in body["answer"].lower() or "band" not in body["answer"].lower()
        for result in body["results"]:
            assert "lakh" not in result["text"]


def test_admin_can_see_admin_document():
    body = search("salary band senior physiotherapists", "admin")
    assert body["results"][0]["doc_id"] == "doc-salary-bands"


def test_clinician_only_protocol_hidden_from_patient():
    body = search("sepsis six bundle NEWS2 escalate critical care", "patient", top_k=20)
    assert "doc-sepsis-protocol" not in [r["doc_id"] for r in body["results"]]


def test_pii_redaction_unit():
    text = "Contact Asha Verma (PT-1042) at asha.verma@example-clinic.test or +91 90000 12345."
    out = redact(text)
    assert "Asha Verma" not in out
    assert "PT-1042" not in out
    assert "asha.verma@example-clinic.test" not in out
    assert "90000" not in out
    assert "[REDACTED_EMAIL]" in out and "[REDACTED_NAME]" in out


def test_pii_redacted_in_search_results():
    # The rescheduling doc contains a fake name, patient ID, email and phone.
    body = search("reschedule outpatient appointment front desk", "patient")
    top = body["results"][0]
    assert top["doc_id"] == "doc-appointment-rescheduling"
    for leaked in ("Asha Verma", "PT-1042", "appointments@example-clinic.test", "90000 12345"):
        assert leaked not in top["text"]
        assert leaked not in body["answer"]


def test_rrf_ranking_returns_relevant_doc_first():
    body = search("home exercises pelvic tilts lower back pain", "patient")
    assert body["results"][0]["doc_id"] == "doc-back-pain-exercises"
    # Fused result carries both rankers' ranks for explainability.
    assert body["results"][0]["bm25_rank"] is not None
    assert body["results"][0]["tfidf_rank"] is not None
    assert body["results"][0]["citation"].startswith("[doc-back-pain-exercises]")


def test_audit_chain_verifies_via_api():
    search("vaccination schedule MMR", "patient")
    body = client.get("/audit/verify").json()
    assert body["valid"] is True
    assert body["entries"] >= 1
    assert audit_log.verify() is True


def test_audit_chain_detects_tampering():
    log = AuditLog()
    log.append("search", {"role": "patient", "returned_doc_ids": ["doc-a"]})
    log.append("search", {"role": "admin", "returned_doc_ids": ["doc-b"]})
    assert log.verify() is True
    log.entries[0]["details"]["returned_doc_ids"] = ["doc-salary-bands"]  # rewrite history
    assert log.verify() is False


def test_validation_rejects_bad_role_and_short_query():
    assert client.post("/search", json={"query": "hello there", "role": "superuser"}).status_code == 422
    assert client.post("/search", json={"query": "x", "role": "patient"}).status_code == 422
    assert client.post("/search", json={"query": "hello there", "role": "patient", "top_k": 99}).status_code == 422
