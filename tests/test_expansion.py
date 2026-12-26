"""Lexicon expansion tests: symmetric, transparent, and honestly bounded."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.lexicon import expand_tokens, expansion_terms
from app.main import app, load_retriever
from app.retrieval import Document, HybridRetriever, tokenize
from scripts.evaluate import evaluate

client = TestClient(app)
retriever = load_retriever()
BASE_DIR = Path(__file__).resolve().parent.parent


def test_expansion_adds_canonical_terms():
    assert expansion_terms(tokenize("shots timetable for my baby")) == [
        "vaccination", "schedule", "children"]
    assert expansion_terms(tokenize("BP jaanch")) == ["hypertension", "check"]
    assert expansion_terms(tokenize("benne novu")) == ["back", "pain"]
    assert expansion_terms(tokenize("blood pressure review")) == ["hypertension"]
    assert expansion_terms(tokenize("sugar control")) == ["diabetes", "glucose"]


def test_expansion_is_noop_for_corpus_wording():
    # Text already using canonical terms gains nothing (no TF inflation).
    assert expansion_terms(tokenize("vaccination schedule children")) == []
    assert expansion_terms(tokenize("hypertension follow up")) == []


def test_expansion_is_symmetric():
    # Document says only the synonym, query says only the canonical term:
    # symmetric expansion must still match them.
    docs = [Document(id="d1", title="Clinic note", allowed_roles=["patient"],
                     text="baby shots are due next week"),
            Document(id="d2", title="Other", allowed_roles=["patient"],
                     text="parking is available near the entrance")]
    r = HybridRetriever(docs)
    assert r.search("vaccination children", role="patient")[0].document.id == "d1"
    # And the reverse direction.
    assert r.search("shots for baby", role="patient")[0].document.id == "d1"
    # With expansion off, the vocabulary gap is real.
    assert r.search("vaccination children", role="patient",
                    use_expansion=False) == []


def test_expansion_never_widens_access():
    # Expansion runs after the policy filter: a code-switch query for a
    # restricted document still cannot reach it as an unauthorised role.
    for role in ("patient", "clinician"):
        ids = [r.document.id for r in retriever.search(
            "sambala eshtu senior physiotherapists", role=role, top_k=20)]
        assert "doc-salary-bands" not in ids
    ids = [r.document.id for r in retriever.search(
        "sambala eshtu senior physiotherapists", role="admin", top_k=5)]
    assert ids[0] == "doc-salary-bands"


def test_expanded_terms_reported_by_api_and_lexicon_served():
    body = client.post("/search", json={
        "query": "magu ge lasike yavaga", "role": "patient"}).json()
    assert body["expanded_terms"] == ["children", "vaccination"]
    assert body["results"][0]["doc_id"] == "doc-vaccination-schedule"
    lexicon = client.get("/lexicon").json()
    assert len(lexicon["groups"]) >= 20
    assert any("novu" in g["triggers"] for g in lexicon["groups"])


def test_eval_subsets_expansion_helps_and_uncovered_still_miss():
    eval_set = json.loads((BASE_DIR / "data" / "eval_queries.json").read_text())["queries"]
    off = evaluate(retriever, eval_set, expand=False)
    on = evaluate(retriever, eval_set, expand=True)
    # Original subset must not regress; hard subset must improve.
    assert on["original"]["recall"] >= off["original"]["recall"]
    assert on["hard"]["recall"] > off["hard"]["recall"]
    # The three deliberately-uncovered spellings still miss with expansion
    # on -- the lexicon's boundary is part of the reported result.
    assert set(on["hard"]["misses"]) == {
        "thika yavaga maguge kodabeku",
        "sakkare kayile ge oota enu",
        "aushadha yavaga togobeku",
    }
    assert expand_tokens(["novu"]) == ["novu", "pain"]
