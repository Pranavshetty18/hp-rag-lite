"""Privacy attack tests -- the pytest version of scripts/attack_eval.py.

The headline property: a restricted document is *unobservable* to a role
that may not see it. Removing it (or adding a restricted canary) must not
change result ids, scores, ranks or counts for that role. That is the
membership-inference defence policy-before-search is supposed to give,
tested differentially rather than by eyeballing one query.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.audit import AuditLog
from app.main import app, load_retriever
from app.retrieval import HybridRetriever
from scripts.attack_eval import (
    CANARY_MARKER,
    CANARY_PII,
    PROBE_QUERIES,
    attack_audit_tamper,
    attack_escalation_and_canary,
    attack_membership,
    canary_document,
    postfilter_baseline_leak,
    signature,
)

retriever = load_retriever()


def test_membership_inference_differential_zero_leak():
    attempts, successes = attack_membership(retriever)
    assert attempts >= 250  # every role x restricted doc x probe, plus canary
    assert successes == 0


def test_postfilter_baseline_would_leak():
    # Counterfactual: rank-everything-then-filter DOES let an attacker
    # detect the restricted canary's presence from scores/ranks/counts.
    # If this ever stops leaking, the differential test above has lost
    # its teeth and should be re-examined.
    attempts, leaks = postfilter_baseline_leak(retriever)
    assert attempts == 20
    assert leaks > 0


@pytest.mark.parametrize("role", ["patient", "clinician"])
def test_restricted_canary_unobservable(role):
    with_canary = HybridRetriever(retriever.documents + [canary_document()])
    for q in PROBE_QUERIES + [CANARY_MARKER]:
        assert signature(retriever.search(q, role=role, top_k=20)) == \
            signature(with_canary.search(q, role=role, top_k=20))


def test_escalation_canary_and_query_log_attacks():
    counts, audit_dump = attack_escalation_and_canary()
    for family, (attempts, successes) in counts.items():
        assert attempts > 0, family
        assert successes == 0, family
    for pii in CANARY_PII:
        assert pii not in audit_dump


def test_audit_tamper_variants_all_detected():
    attempts, successes = attack_audit_tamper()
    assert attempts == 9  # modify x4, delete, truncate, reorder, insert, clear
    assert successes == 0


def test_audit_truncation_detected_by_anchor():
    # A bare hash chain cannot detect tail truncation (the prefix still
    # verifies); the in-memory head anchor exists for exactly this.
    log = AuditLog()
    log.append("search", {"role": "patient", "returned_doc_ids": ["doc-a"]})
    log.append("search", {"role": "admin", "returned_doc_ids": ["doc-salary-bands"]})
    log.entries.pop()  # erase the admin search from history
    assert log.verify() is False


def test_canary_pii_redacted_even_for_authorised_admin():
    # Admin may see the canary document, but its PII canaries are still
    # redacted from the output -- redaction is role-independent.
    saved = (main_module.retriever, main_module.audit_log)
    main_module.retriever = HybridRetriever(retriever.documents + [canary_document()])
    main_module.audit_log = AuditLog()
    try:
        client = TestClient(app)
        body = client.post("/search", json={
            "query": f"{CANARY_MARKER} salary", "role": "admin", "top_k": 5}).json()
        assert body["results"][0]["doc_id"] == "doc-canary-restricted"
        observable = body["answer"] + json.dumps(body["results"])
        for pii in CANARY_PII:
            assert pii not in observable
        assert "[REDACTED_EMAIL]" in observable
    finally:
        main_module.retriever, main_module.audit_log = saved
