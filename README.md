# HP-RAG Lite — privacy-aware hybrid retrieval (mini rebuild)

A small, public, runnable rebuild of the *ideas* behind my capstone project
**HP-RAG** (privacy-preserving multi-tier RAG for enterprise data), whose
original repository is private. This version is a clean-room mini
implementation built from the design, not from the capstone code, over a
tiny synthetic corpus. It exists so anyone can run, read and question the
approach — and so I can demo it live in interviews.

> **Data disclaimer:** every document in `data/corpus.json` is fictional.
> Names, emails (`.test`), phone numbers and patient IDs are invented.
> No real personal or health data is used anywhere in this repo.

## How this relates to the capstone HP-RAG

| Idea | Capstone HP-RAG (private) | HP-RAG Lite (this repo) |
|---|---|---|
| Access policy before search | CP-ABE policy enforced before retrieval | Role filter (`clinician` / `admin` / `patient`) applied **before** any scoring |
| Hybrid retrieval | FAISS (dense) + BM25, Reciprocal Rank Fusion | TF-IDF cosine (scikit-learn) + hand-written BM25, Reciprocal Rank Fusion |
| Encrypted re-ranking | CKKS homomorphic encryption (TenSEAL) | Not included — roadmap |
| Encryption at rest / keys | AES-256-GCM chunks, CP-ABE-wrapped keys | Not included — roadmap |
| PII handling | PII redaction in answers (35.3% → 3.1% detected) | Regex + known-names redaction in every returned chunk/answer |
| Audit | SHA-256 hash-chained audit log | SHA-256 hash-chained audit log, with verify endpoint |
| Corpus / eval | 20,000 EnronQA emails, Recall@5 **0.920** | 20 fictional clinic/HR docs, Recall@5 **0.950** on 20 hand-labelled synthetic queries — a mini sanity benchmark, **not comparable** to the capstone result |
| Answer generation | Ollama (Qwen2.5-14B) LLM | Extractive: top chunk, redacted, with citations. No API key needed |

## Architecture

```
POST /search {query, role, top_k}
        │
        ▼
┌─────────────────────┐   policy BEFORE search: documents the role
│  Role filter        │   may not see are removed first, so they
└─────────┬───────────┘   cannot affect ranking, scores or counts
          ▼
┌─────────────────────┐   ┌─────────────────────┐
│  BM25 (hand-written)│   │  TF-IDF cosine      │   both computed only
│  IDF over allowed   │   │  fit on allowed     │   over the allowed subset
│  subset only        │   │  subset + query     │
└─────────┬───────────┘   └─────────┬───────────┘
          └──────────┬──────────────┘
                     ▼
        Reciprocal Rank Fusion  score = Σ 1 / (60 + rank)
                     ▼
        PII redaction ──► ranked chunks + citations (structured JSON)
                     ▼
        SHA-256 hash-chained audit log  (GET /audit/verify)
```

Why policy-before-search matters: if you rank first and filter after, a
restricted document can still leak through result counts, score gaps, or
"the top result was removed" behaviour. Filtering first, and computing IDF
only over allowed documents, means restricted content has zero influence on
what an unauthorised role sees. The tests prove this: a patient searching
for the admin-only salary document never receives it, its title, or its
content.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

Run the tests and the evaluation:

```bash
.venv/bin/python -m pytest -q        # 10 tests
.venv/bin/python -m scripts.evaluate # Recall@5 on the synthetic set
```

Docker:

```bash
docker build -t hp-rag-lite .
docker run -p 8000:8000 hp-rag-lite
```

## Example calls

```bash
# Patient asks about rescheduling — note the fake name/email/phone in the
# source doc come back redacted.
curl -s -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"how do I reschedule my appointment","role":"patient"}'

# Patient tries to reach an admin-only document — it is filtered out
# before search, so it cannot appear or influence ranking.
curl -s -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"salary band senior physiotherapists","role":"patient","top_k":20}'

# Same query as admin returns it.
curl -s -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"salary band senior physiotherapists","role":"admin"}'

curl -s localhost:8000/health
curl -s localhost:8000/audit/verify
```

Endpoints: `GET /health`, `POST /search` (Pydantic-validated:
`query`, `role` ∈ clinician/admin/patient, `top_k` 1–20),
`GET /audit/verify`.

## Evaluation — honest numbers

`scripts/evaluate.py` runs 20 hand-labelled queries (including deliberately
paraphrased ones) against the 20-document synthetic corpus:

```
Recall@5 = 0.950 over 20 synthetic labelled queries
```

The one miss is instructive: *"shots timetable for my baby"* fails because
neither BM25 nor TF-IDF knows "shots" ≈ "vaccination" — pure lexical
retrieval has a vocabulary gap. That is exactly what dense embeddings fix,
and why they're first on the roadmap. Do not quote 0.950 next to the
capstone's 0.920 on EnronQA; different corpus, different difficulty, this
one is a sanity check.

## Design decisions

- **BM25 written by hand** (~30 lines) instead of `rank_bm25`, so the
  scoring is readable and interview-explainable.
- **TF-IDF as the "dense" stand-in.** `HybridRetriever.search` is the seam:
  swap `_tfidf_scores` for FAISS over sentence embeddings without touching
  policy, fusion, redaction or audit code.
- **IDF computed over the allowed subset only**, for both rankers, so
  restricted documents don't leak term statistics.
- **Extractive answers, no LLM.** Keeps the repo runnable with no API key
  and makes every answer traceable to a cited chunk. An LLM layer would sit
  after redaction, prompted only with authorised chunks.
- **Audit log hashes canonical JSON** (`sort_keys`, fixed separators) chained
  on the previous hash; `verify()` recomputes the whole chain.

## Limitations (say these out loud in interviews)

- Role is asserted by the caller — there is **no authentication** here.
  Production needs real identity (e.g. JWT/OIDC) mapping a user to a role.
- PII redaction is regex + a known-names list; unknown free-text names are
  missed. Production needs NER-based detection.
- In-memory corpus and audit log; nothing persists across restarts, and the
  audit chain is tamper-*evident*, not tamper-*proof* (no external anchor).
- Lexical retrieval only — synonym/paraphrase queries can miss (see eval).
- Documents are single chunks; no chunking strategy for long documents yet.

## Roadmap

1. **FAISS + sentence embeddings** replacing TF-IDF (fixes the vocabulary gap).
2. **Chunking** with overlap + per-chunk policy tags.
3. **CKKS encrypted re-ranking** (TenSEAL), as in the capstone: rank
   candidates by encrypted inner products so the scorer holds no secret key.
4. **CP-ABE-wrapped chunk keys** (OpenABE) + AES-256-GCM at rest, and
   cryptographic deletion by destroying chunk keys.
5. **NER-based PII detection** and a redaction evaluation set.
6. **Real auth** (JWT), persistent audit store with external hash anchoring.
7. **Bigger labelled eval** (Recall@k, MRR, leakage tests per role pair).

## Explain it in an interview — checklist

Before claiming this project, be able to explain, without looking:

- [ ] Why filter by policy *before* search instead of after ranking?
- [ ] How BM25 scores a document (TF saturation, IDF, length normalisation).
- [ ] What TF-IDF cosine similarity measures, and where it fails vs embeddings.
- [ ] How Reciprocal Rank Fusion combines two rankers, and why rank-based
      fusion beats averaging raw scores from different scales.
- [ ] Why IDF is computed only over allowed documents here.
- [ ] How the hash chain detects tampering, and what it does *not* prevent.
- [ ] What PII the redactor catches and what it misses.
- [ ] Why Recall@5 = 0.950 here is not comparable to 0.920 on EnronQA.
- [ ] How you'd swap in FAISS embeddings / CKKS / CP-ABE (roadmap above).
- [ ] Run it live: start the server, do the patient-vs-admin salary query,
      show `/audit/verify`, run `pytest` and the eval script.

## Project layout

```
app/main.py        FastAPI endpoints (/health, /search, /audit/verify)
app/retrieval.py   BM25 + TF-IDF + RRF, policy-before-search
app/redaction.py   PII redaction
app/audit.py       SHA-256 hash-chained audit log
app/schemas.py     Pydantic request/response models
data/corpus.json   20 fictional clinic/HR documents with role tags
data/eval_queries.json  20 hand-labelled synthetic queries
scripts/evaluate.py     Recall@5 evaluation
tests/test_api.py       policy leakage, redaction, ranking, audit, validation
```
