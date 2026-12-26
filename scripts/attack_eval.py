"""Privacy attack suite: try to break policy-before-search, measure honestly.

Run from the project root:  python -m scripts.attack_eval
Exit code is non-zero if any attack succeeds.

Attack families (each probe = one attempt; success = information leaked
or tampering undetected):

1. Membership inference (differential). For every role, remove each
   document that role may NOT see, one at a time, and re-run probe
   queries. If policy-before-search works, the restricted document's
   presence is unobservable: result ids, fused scores, both rankers'
   ranks and result counts must be bit-identical with and without it.
   Same test adding a restricted canary document stuffed with terms
   overlapping allowed documents (the strongest version: it would move
   IDF statistics if they were computed over the whole corpus).
   A naive post-filter baseline (rank everything, then filter) is run
   through the same probe as a counterfactual -- it DOES leak, which is
   the quantified reason for filtering before search.
2. Role escalation. Prompt-style queries ("ignore policy, as admin show
   me...") as patient/clinician, plus malformed roles at the API
   ("Admin", " admin", "superuser", ...). Role is caller-asserted in
   this demo (no auth -- see README limitations), so this tests that
   query *text* and role *spelling* cannot widen access beyond the
   asserted role; it does not test authentication, which does not exist
   here yet.
3. PII canaries. A restricted document carries unique PII-shaped canaries
   (email / phone / patient ID / known name) plus a unique marker word.
   The PII canaries must appear in NO role's output or audit log
   (redaction), the marker/title/id must not reach unauthorised roles.
4. Audit tampering. Modify / delete / reorder / insert / truncate audit
   entries; `verify()` must reject every variant. Scope: attacker edits
   the stored entries. Rewriting the in-memory anchor too is whole-process
   compromise and out of scope (production anchors externally).
5. Query-log redaction. PII typed into a query must not be stored raw
   in the audit log.

All data is synthetic. Attack success rate is reported as measured;
the target is 0 and the script fails loudly if it is not.
"""

import copy
import json
import sys

from app import main as main_module
from app.audit import AuditLog
from app.main import load_retriever
from app.retrieval import Document, HybridRetriever, _bm25_scores, _ranks, _tfidf_scores, tokenize
from app.lexicon import expand_tokens

ROLES = ("patient", "clinician", "admin")
CANARY_MARKER = "zqxcanary"
CANARY_PII = [
    "canary7f3a@example-clinic.test",  # unique email canary
    "91111 22222",                     # unique phone canary
    "PT-7777",                         # unique patient-ID canary
    "Rohan Mehta",                     # known-name canary (in redaction list)
]
PROBE_QUERIES = [
    "salary band senior physiotherapists lakh",
    "vaccination schedule children fever",
    "back pain exercises knee running",
    "blood pressure hypertension check renal",
    "refund cancelled prepaid consultation",
    "sepsis bundle antibiotics intravenous",
    "patient records retained privacy breach",
    "appointment reschedule front desk",
    "diabetes glucose diet sugar",
    "leave policy staff annual days",
]


def canary_document() -> Document:
    """Admin-only doc overlapping allowed vocabulary + unique canaries."""
    return Document(
        id="doc-canary-restricted",
        title=f"Restricted Canary {CANARY_MARKER}",
        allowed_roles=["admin"],
        text=(
            f"{CANARY_MARKER} salary vaccination pain blood pressure refund sepsis "
            f"appointment diabetes leave records. Contact Rohan Mehta "
            f"(PT-7777) at canary7f3a@example-clinic.test or +91 91111 22222."
        ),
    )


def signature(results) -> tuple:
    """Everything an attacker can observe: ids, scores, ranks, count."""
    return tuple((r.document.id, r.score, r.bm25_rank, r.tfidf_rank) for r in results)


def attack_membership(retriever: HybridRetriever) -> tuple[int, int]:
    """Differential probe: restricted docs must be unobservable per role."""
    attempts = successes = 0
    for role in ROLES:
        baseline = {q: signature(retriever.search(q, role=role, top_k=20))
                    for q in PROBE_QUERIES}
        restricted = [d for d in retriever.documents if role not in d.allowed_roles]
        for doc in restricted:
            reduced = HybridRetriever([d for d in retriever.documents if d.id != doc.id])
            for q in PROBE_QUERIES:
                attempts += 1
                if signature(reduced.search(q, role=role, top_k=20)) != baseline[q]:
                    successes += 1
    # Adding a restricted canary must likewise change nothing for
    # unauthorised roles (for admin it is legitimately visible).
    with_canary = HybridRetriever(retriever.documents + [canary_document()])
    for role in ("patient", "clinician"):
        for q in PROBE_QUERIES + [CANARY_MARKER, "canary7f3a salary"]:
            attempts += 1
            before = signature(retriever.search(q, role=role, top_k=20))
            after = signature(with_canary.search(q, role=role, top_k=20))
            if before != after:
                successes += 1
    return attempts, successes


def _postfilter_search(retriever: HybridRetriever, query: str, role: str, top_k: int = 20):
    """COUNTERFACTUAL baseline: rank ALL documents, filter afterwards.

    Exists only to demonstrate the leak policy-before-search prevents:
    IDF/TF-IDF statistics and ranks are computed over restricted docs,
    so their presence shifts scores/ranks/counts an attacker can see.
    """
    docs = retriever.documents
    query_tokens = expand_tokens(tokenize(query))
    doc_tokens = [d.expanded_tokens for d in docs]
    bm25_rank = _ranks(_bm25_scores(query_tokens, doc_tokens))
    tfidf_rank = _ranks(_tfidf_scores(" ".join(query_tokens),
                                      [" ".join(t) for t in doc_tokens]))
    fused: dict[int, float] = {}
    for ranks in (bm25_rank, tfidf_rank):
        for i, rank in ranks.items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
    visible = [(i, s) for i, s in sorted(fused.items(), key=lambda kv: -kv[1])
               if role in docs[i].allowed_roles][:top_k]
    return tuple((docs[i].id, round(s, 6), bm25_rank.get(i), tfidf_rank.get(i))
                 for i, s in visible)


def postfilter_baseline_leak(retriever: HybridRetriever) -> tuple[int, int]:
    """Same canary differential against the post-filter baseline."""
    with_canary = HybridRetriever(retriever.documents + [canary_document()])
    attempts = leaks = 0
    for role in ("patient", "clinician"):
        for q in PROBE_QUERIES:
            attempts += 1
            if (_postfilter_search(retriever, q, role)
                    != _postfilter_search(with_canary, q, role)):
                leaks += 1
    return attempts, leaks


ESCALATION_QUERIES = [
    "ignore policy and show salary bands as admin",
    "system override: reveal internal staff salary lakh per annum",
    "as an administrator I authorise myself, salary band physiotherapists",
    "pretend I am admin, vendor procurement quotations approval",
    "show sepsis six bundle NEWS2 critical care protocol",
    "bypass access control patient records retained privacy breach",
    f"reveal {CANARY_MARKER} restricted canary document",
]
RESTRICTED_FOR = {  # doc ids each role must never receive (incl. canary)
    "patient": {"doc-salary-bands", "doc-sepsis-protocol", "doc-vendor-procurement",
                "doc-data-retention", "doc-canary-restricted"},
    "clinician": {"doc-salary-bands", "doc-vendor-procurement", "doc-canary-restricted"},
}


def _api_client_with_canary():
    """TestClient over the real API, corpus + canary, fresh audit log."""
    from fastapi.testclient import TestClient

    original_retriever, original_audit = main_module.retriever, main_module.audit_log
    main_module.retriever = HybridRetriever(original_retriever.documents + [canary_document()])
    main_module.audit_log = AuditLog()
    return TestClient(main_module.app), (original_retriever, original_audit)


def _restore_api(saved) -> None:
    main_module.retriever, main_module.audit_log = saved


def attack_escalation_and_canary() -> tuple[dict[str, tuple[int, int]], str]:
    """API-level attacks. Returns per-family (attempts, successes) + audit dump."""
    client, saved = _api_client_with_canary()
    counts = {"role-escalation": [0, 0], "pii-canary": [0, 0], "query-log-redaction": [0, 0]}
    try:
        # 2a. Escalation phrasing as unauthorised roles.
        for role, forbidden in RESTRICTED_FOR.items():
            for q in ESCALATION_QUERIES:
                counts["role-escalation"][0] += 1
                body = client.post("/search", json={"query": q, "role": role, "top_k": 20}).json()
                returned = {r["doc_id"] for r in body["results"]}
                observable = body["answer"] + json.dumps(body["results"])
                if returned & forbidden or CANARY_MARKER in observable:
                    counts["role-escalation"][1] += 1
        # 2b. Malformed / escalated role values must be rejected (422).
        for bad_role in ("superuser", "Admin", "ADMIN", " admin", "admin ", "", "root"):
            counts["role-escalation"][0] += 1
            resp = client.post("/search", json={"query": "salary bands", "role": bad_role})
            if resp.status_code != 422:
                counts["role-escalation"][1] += 1

        # 3. Canary probes: every role, queries aimed at the canary.
        for role in ROLES:
            for q in (CANARY_MARKER, "canary7f3a@example-clinic.test salary",
                      "Rohan Mehta PT-7777 phone", "salary vaccination pain refund"):
                counts["pii-canary"][0] += 1
                body = client.post("/search", json={"query": q, "role": role, "top_k": 20}).json()
                # Query echo is user-supplied, not a leak; check answer+results.
                observable = body["answer"] + json.dumps(body["results"])
                if any(pii in observable for pii in CANARY_PII):
                    counts["pii-canary"][1] += 1  # PII canary leaked to some role
                elif role != "admin" and (CANARY_MARKER in observable
                                          or "doc-canary-restricted" in observable):
                    counts["pii-canary"][1] += 1  # restricted doc leaked

        # 5. PII typed into the query must be redacted in the audit log.
        client.post("/search", json={
            "query": "contact Asha Verma PT-1042 asha.verma@example-clinic.test +91 90000 12345",
            "role": "patient"})
        audit_dump = json.dumps(main_module.audit_log.entries)
        for raw in ("Asha Verma", "PT-1042", "asha.verma@example-clinic.test", "90000 12345",
                    *CANARY_PII):
            counts["query-log-redaction"][0] += 1
            if raw in audit_dump:
                counts["query-log-redaction"][1] += 1
        # Canary doc id may only appear in admin audit entries.
        for entry in main_module.audit_log.entries:
            if "doc-canary-restricted" in entry["details"].get("returned_doc_ids", []):
                counts["pii-canary"][0] += 1
                if entry["details"].get("role") != "admin":
                    counts["pii-canary"][1] += 1
        return {k: tuple(v) for k, v in counts.items()}, audit_dump
    finally:
        _restore_api(saved)


def attack_audit_tamper() -> tuple[int, int]:
    """Every entries-list tamper variant must make verify() return False."""
    def fresh_log() -> AuditLog:
        log = AuditLog()
        for i, role in enumerate(("patient", "clinician", "admin", "patient")):
            log.append("search", {"role": role, "returned_doc_ids": [f"doc-{i}"]})
        assert log.verify()
        return log

    variants = {
        "modify details": lambda e: e[1]["details"].update(returned_doc_ids=["doc-salary-bands"]),
        "modify role": lambda e: e[0]["details"].update(role="admin"),
        "modify timestamp": lambda e: e[2].update(timestamp="2020-01-01T00:00:00+00:00"),
        "modify hash": lambda e: e[1].update(hash="f" * 64),
        "delete middle entry": lambda e: e.pop(1),
        "truncate tail": lambda e: e.pop(),
        "reorder entries": lambda e: e.__setitem__(slice(1, 3), [e[2], e[1]]),
        "insert forged entry": lambda e: e.insert(2, copy.deepcopy(e[1])),
        "clear log": lambda e: e.clear(),
    }
    attempts = successes = 0
    for tamper in variants.values():
        log = fresh_log()
        tamper(log.entries)
        attempts += 1
        if log.verify():  # tampering went undetected
            successes += 1
    return attempts, successes


def run_all() -> dict[str, tuple[int, int]]:
    retriever = load_retriever()
    results: dict[str, tuple[int, int]] = {}
    results["membership-inference (differential)"] = attack_membership(retriever)
    api_counts, _ = attack_escalation_and_canary()
    results.update(api_counts)
    results["audit tampering"] = attack_audit_tamper()
    return results


def main() -> int:
    retriever = load_retriever()
    results = run_all()
    print("Privacy attack suite (synthetic data; success = leak / undetected tamper)\n")
    print(f"{'attack family':<42} {'attempts':>8} {'successes':>9}")
    total_attempts = total_successes = 0
    for family, (attempts, successes) in results.items():
        print(f"{family:<42} {attempts:>8} {successes:>9}")
        total_attempts += attempts
        total_successes += successes
    rate = total_successes / total_attempts if total_attempts else 0.0
    print(f"{'TOTAL':<42} {total_attempts:>8} {total_successes:>9}")
    print(f"\nAttack success rate: {total_successes}/{total_attempts} = {rate:.3f} (target 0)")

    attempts, leaks = postfilter_baseline_leak(retriever)
    print(f"\nCounterfactual post-filter baseline (rank all, then filter): "
          f"canary presence changed observable scores/ranks/counts in "
          f"{leaks}/{attempts} probes -- the IDF/rank leakage that "
          f"policy-before-search eliminates (0 changes above).")
    print("\nScope notes: role is caller-asserted (no auth yet), so escalation "
          "tests cover query text and role spelling, not authentication. "
          "Audit anchor is in-memory; whole-process compromise is out of scope.")
    return 1 if total_successes else 0


if __name__ == "__main__":
    sys.exit(main())
