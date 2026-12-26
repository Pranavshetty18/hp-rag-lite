# HP-RAG Lite — privacy-aware hybrid retrieval (mini rebuild)

A small, public, runnable rebuild of the *ideas* behind my capstone project
**HP-RAG** (privacy-preserving multi-tier RAG for enterprise data), whose
original repository is private. This version is a clean-room mini
implementation built from the design, not from the capstone code, over a
tiny synthetic corpus. It exists so anyone can run, read and question the
approach — and so I can demo it live in interviews.

The point of this repo is not "another RAG demo". It is a **privacy claim
with a proof attached**: restricted documents are filtered out *before*
search, and an attack suite (`scripts/attack_eval.py`) tries to detect
their presence anyway — membership-inference probes, role-escalation
phrasing, PII canaries, audit tampering. Measured attack success rate:
**0/318**. A counterfactual post-filter baseline run through the same
probe leaks in **7/20** cases, which is the quantified reason for the
design.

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
| PII handling | PII redaction in answers (35.3% → 3.1% detected) | Regex + known-names redaction in every returned chunk/answer, and in the audit log's copy of the query |
| Audit | SHA-256 hash-chained audit log | SHA-256 hash-chained audit log + head anchor (truncation detection), verify endpoint |
| Corpus / eval | 20,000 EnronQA emails, Recall@5 **0.920** | 20 fictional clinic/HR docs; Recall@5 **1.000** on the original 20 synthetic queries and **0.812** on 16 hard paraphrase/code-switch queries (see Evaluation) — a mini sanity benchmark, **not comparable** to the capstone result |
| Answer generation | Ollama (Qwen2.5-14B) LLM | Extractive: top chunk, redacted, with citations. No API key needed |

## Architecture

```mermaid
flowchart TD
    A["POST /search {query, role, top_k}"] --> B{"Policy filter<br/>BEFORE search"}
    B -->|"allowed subset only"| C["Lexicon expansion<br/>synonyms / abbreviations /<br/>romanised Kannada-Hindi<br/>(symmetric, reported in response)"]
    C --> D["BM25 (hand-written)<br/>IDF over allowed subset"]
    C --> E["TF-IDF cosine<br/>fit on allowed subset + query"]
    D --> F["Reciprocal Rank Fusion<br/>score = Σ 1 / (60 + rank)"]
    E --> F
    F --> G["PII redaction<br/>every chunk + answer"]
    G --> H["Ranked chunks + citations<br/>+ expanded_terms"]
    H --> I["SHA-256 hash-chained audit log<br/>redacted query, head anchor<br/>GET /audit/verify"]
    B -.->|"restricted docs never<br/>reach scoring, IDF,<br/>ranks or counts"| X["✕ excluded"]
```

Why policy-before-search matters: if you rank first and filter after, a
restricted document still leaks. Its terms shift IDF statistics, its rank
pushes visible documents down, and result counts change when it is added
or removed — an attacker who can query repeatedly can detect the
document's presence and probe its vocabulary without ever seeing it
(membership inference). Filtering first, and computing IDF only over
allowed documents, makes restricted content *unobservable*: the attack
suite proves this differentially — removing each restricted document, or
adding a restricted canary stuffed with overlapping terms, changes
**nothing** an unauthorised role can see (ids, scores, both rankers'
ranks, counts all bit-identical), while the same probe against a
rank-then-filter baseline detects the canary in 7/20 cases.

## Threat model

| Attacker | Attack | Defence | Test / evidence |
|---|---|---|---|
| Unauthorised role (e.g. patient) probing repeatedly | Membership inference: detect a restricted doc's presence/vocabulary from score, rank or count shifts | Policy filter before scoring; IDF/TF-IDF computed only over the allowed subset | `attack_membership`: 264 differential probes (every role × restricted doc × probe query, plus canary addition), **0 observable changes** |
| Same, against a naive design | Same probe vs rank-then-filter | — (counterfactual baseline, kept in the suite to show the leak is real) | `postfilter_baseline_leak`: canary detected in **7/20** probes |
| Patient/clinician using prompt-style text | Role escalation by phrasing ("ignore policy, as admin show salary…") or malformed role values (`Admin`, ` admin`, `superuser`) | Role is a validated enum; query text has no path to widen access; expansion runs after filtering | 21 escalation attempts, **0 successes** (restricted ids/marker never returned; bad roles → 422) |
| Any role | Extract PII from a restricted doc (unique email/phone/patient-ID/name canaries + marker word) | Restricted doc never scored for unauthorised roles; redaction is role-independent, so PII canaries don't appear even for authorised admin | 16 canary probes across all roles + audit entries, **0 leaks** |
| Attacker who can edit stored audit entries | Modify / delete / reorder / insert / truncate / clear entries to rewrite history | SHA-256 hash chain + in-memory head anchor (count + head hash) so tail truncation — invisible to a bare chain — is also caught | 9 tamper variants, **0 undetected** |
| Anyone reading the audit log later | Recover PII a user typed into a query | Query is redacted before it is logged | 8 checks (typed PII + canaries absent from log dump), **0 leaks** |

Out of scope, stated plainly: role is caller-asserted — there is **no
authentication** yet, so "escalation" tests cover query text and role
spelling, not identity. The audit anchor lives in-process; an attacker
who can rewrite the whole process defeats it (production anchors
externally). Timing side channels are not measured.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

Run the tests, the evaluation and the attack suite:

```bash
.venv/bin/python -m pytest -q            # 24 tests
.venv/bin/python -m scripts.evaluate     # Recall@5/MRR off vs on, latency, scaling
.venv/bin/python -m scripts.attack_eval  # attack success rate (exit 1 if any succeed)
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

# Same query as admin returns it. So does the romanised-Kannada version —
# and the response reports the lexicon terms that were added.
curl -s -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"sambala eshtu senior physiotherapists ge","role":"admin"}'

# Code-switch query a patient might actually type: "when vaccine for baby?"
curl -s -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"magu ge lasike yavaga kodabeku","role":"patient"}'

curl -s localhost:8000/health
curl -s localhost:8000/lexicon       # the full expansion table, nothing hidden
curl -s localhost:8000/audit/verify
```

Endpoints: `GET /health`, `POST /search` (Pydantic-validated:
`query`, `role` ∈ clinician/admin/patient, `top_k` 1–20; response
includes `expanded_terms`), `GET /lexicon`, `GET /audit/verify`.

## Transparent lexicon expansion

Lexical retrieval has a vocabulary gap: "shots for my baby", "BP jaanch",
"benne novu" (romanised Kannada, back pain) share almost no tokens with
the documents that answer them. Embeddings close that gap opaquely;
`app/lexicon.py` closes part of it with a readable table — synonyms
(shots/jab → vaccination, sugar → diabetes/glucose), abbreviations
(BP → hypertension, IV/drip → intravenous, MI → myocardial infarction),
and romanised Kannada/Hindi code-switch terms (novu/dard → pain,
magu/baccha → children, lasike/tika → vaccination, sambala/tankhwah →
salary, …). Expansion *adds* canonical terms to both documents and
queries (symmetric), only after the policy filter, and the API reports
exactly which terms were added. `GET /lexicon` serves the whole table.

Honest bounds: this is a small hand-written **synthetic** lexicon.
Romanised spellings vary in the wild; the table covers only the variants
listed, and the eval set deliberately includes three queries whose
spellings are *not* in it (`thika…maguge`, `sakkare…oota`, `aushadha…`) —
they still miss, by design, so the boundary is measured rather than
hidden. The same author wrote the lexicon and the hard queries, so the
hard-subset gain below is an upper bound for *seen* vocabulary, not
evidence of generalisation to unseen phrasing. MI is in the lexicon but
no corpus document is about MI, so that entry is untested by the eval.

## Evaluation — honest numbers

`scripts/evaluate.py`, 20 fictional documents, 36 hand-labelled synthetic
queries (20 original + 16 hard paraphrase/abbreviation/code-switch),
expansion off vs on with everything else identical:

| subset | n | Recall@5 off | Recall@5 on | MRR@5 off | MRR@5 on |
|---|---|---|---|---|---|
| original | 20 | 0.950 | **1.000** | 0.925 | **1.000** |
| hard | 16 | 0.312 | **0.812** | 0.281 | **0.812** |
| all | 36 | 0.667 | **0.917** | 0.639 | **0.917** |

Subsets are reported separately so hard-query gains can't hide an
original-set regression (there is none: the one original miss,
"shots timetable for my baby", is fixed by expansion). The 3 remaining
misses are exactly the deliberately-uncovered spellings above. MRR@5
equals Recall@5 with expansion on because every hit ranks first on this
tiny corpus — a property of the toy data, not a claim about real corpora.
Do not quote these numbers next to the capstone's 0.920 on EnronQA;
different corpus, different difficulty, this is a sanity benchmark.

Latency (this machine, 360 query runs at 20 docs): p50 ≈ 1.4 ms,
p95 ≈ 1.9 ms. Synthetic scaling (corpus duplicated with perturbed ids;
quality not measured at scale, duplicates distort IDF):

| docs | allowed (patient) | policy filter | search p50 | search p95 |
|---|---|---|---|---|
| 20 | 7 | 0.001 ms | ≈1.7 ms | ≈1.8 ms |
| 200 | 70 | 0.006 ms | ≈5.0 ms | ≈5.6 ms |
| 1,000 | 350 | 0.028 ms | ≈19 ms | ≈21 ms |
| 2,000 | 700 | 0.062 ms | ≈38 ms | ≈42–70 ms (noisy across runs) |

Policy filtering is a linear scan and stays sub-millisecond; search
latency is dominated by refitting TF-IDF per query over the allowed
subset — the deliberate privacy choice (IDF never sees restricted
documents). Production would precompute per-role indexes and pay the
filter cost once per role, not per query.

Attack suite (`scripts/attack_eval.py`): **0 successes / 318 attempts**
(membership-inference 0/264, role-escalation 0/21, PII canary 0/16,
query-log redaction 0/8, audit tampering 0/9), vs 7/20 observable leaks
for the post-filter counterfactual on the canary probe.

## Design decisions

- **Policy before search, IDF over the allowed subset only** — the whole
  point; see threat model. The differential test is the proof, not the
  assertion.
- **BM25 written by hand** (~30 lines) instead of `rank_bm25`, so the
  scoring is readable and interview-explainable.
- **TF-IDF as the "dense" stand-in.** `HybridRetriever.search` is the seam:
  swap `_tfidf_scores` for FAISS over sentence embeddings without touching
  policy, fusion, redaction or audit code. Note the privacy subtlety:
  a shared embedding index fit/built over all documents reintroduces the
  same leakage question — per-role indexes or policy-aware ANN are the
  production answer.
- **Lexicon expansion is data, not a model** — auditable line by line,
  reported per-response, and bounded honestly by the uncovered-spelling
  misses.
- **Extractive answers, no LLM.** Keeps the repo runnable with no API key
  and makes every answer traceable to a cited chunk. An LLM layer would sit
  after redaction, prompted only with authorised chunks.
- **Audit log hashes canonical JSON** (`sort_keys`, fixed separators)
  chained on the previous hash, plus a head anchor; `verify()` recomputes
  the whole chain and checks the anchor.

## Limitations (say these out loud in interviews)

- Role is asserted by the caller — there is **no authentication** here.
  Production needs real identity (e.g. JWT/OIDC) mapping a user to a role.
  Until then the privacy proof is "given the asserted role, restricted
  docs are unobservable", not "users can't claim a role".
- PII redaction is regex + a known-names list; unknown free-text names are
  missed. Production needs NER-based detection.
- In-memory corpus and audit log; nothing persists across restarts, and the
  audit chain is tamper-*evident*, not tamper-*proof* (anchor is in-process,
  no external WORM store).
- Lexical retrieval + hand lexicon only — unseen synonyms/spellings miss
  (measured: 3/16 hard queries). Embeddings are the general fix.
- Corpus/eval are tiny and synthetic; duplicated-doc scaling measures
  compute cost, not quality at scale. Timing side channels unmeasured.
- Documents are single chunks; no chunking strategy for long documents yet.

## Roadmap

1. **FAISS + sentence embeddings** replacing TF-IDF, with per-role indexes
   so the membership-inference property survives the swap (re-run the
   attack suite against it).
2. **Chunking** with overlap + per-chunk policy tags.
3. **CKKS encrypted re-ranking** (TenSEAL), as in the capstone: rank
   candidates by encrypted inner products so the scorer holds no secret key.
4. **CP-ABE-wrapped chunk keys** (OpenABE) + AES-256-GCM at rest, and
   cryptographic deletion by destroying chunk keys.
5. **NER-based PII detection** and a redaction evaluation set.
6. **Real auth** (JWT), persistent audit store with external hash anchoring.
7. **Bigger labelled eval** (Recall@k, MRR, leakage tests per role pair)
   with queries written by someone other than the lexicon author.

## Interview talking points

- **Why policy-before-search, in one breath:** "Post-filtering leaks
  through statistics, not documents. IDF is computed over the whole
  corpus, so a restricted document containing a rare term lowers that
  term's IDF for everyone; its rank also displaces visible results and
  changes counts. An attacker issuing probe queries can detect the
  document's existence and test guesses about its vocabulary — membership
  inference — without ever receiving it. I filter first and compute IDF
  only over the allowed subset, then prove unobservability
  differentially: add/remove restricted docs, assert ids/scores/ranks/
  counts are bit-identical. 264 probes, zero changes; the post-filter
  version of the same code leaks in 7 of 20 probes."
- **Why IDF specifically:** BM25/TF-IDF scores are corpus statistics.
  Any statistic computed over data the caller may not see is a covert
  channel from that data to the caller. The fix is to make every
  statistic a function of the allowed subset only.
- **The cost of the fix:** per-role statistics/indexes (memory × roles,
  or refit per query as here — measured: filter 0.06 ms at 2,000 docs,
  TF-IDF refit dominates at p50 ≈38 ms). That's the honest trade-off to
  name before the interviewer does.
- **Lexicon vs embeddings:** the lexicon is transparent and exact for
  known code-switch vocabulary (hard Recall@5 0.312 → 0.812), and its
  failure boundary is measurable (uncovered spellings still miss).
  Embeddings generalise but are opaque and, if the index is built over
  all documents, reopen the leakage question. I'd ship embeddings with
  per-role indexes and keep the attack suite as the regression test.
- **Audit chain:** hash-chaining detects edits; it cannot detect tail
  truncation (the prefix verifies), so there's a head anchor — and the
  anchor must be external in production or it's theatre.
- **Numbers discipline:** Recall@5 1.000/0.812 here vs 0.920 capstone on
  EnronQA are not comparable; the synthetic set is a sanity check with
  known-author bias, stated in the README rather than buried.

Before claiming this project, be able to explain, without looking:

- [ ] Why filter by policy *before* search instead of after ranking? (IDF leakage)
- [ ] How the differential membership-inference test works, and why the
      post-filter baseline leaking 7/20 matters.
- [ ] How BM25 scores a document (TF saturation, IDF, length normalisation).
- [ ] What TF-IDF cosine similarity measures, and where it fails vs embeddings.
- [ ] How Reciprocal Rank Fusion combines two rankers, and why rank-based
      fusion beats averaging raw scores from different scales.
- [ ] How lexicon expansion works symmetrically, and where it stops working.
- [ ] How the hash chain + anchor detect tampering, and what they do *not* prevent.
- [ ] What PII the redactor catches and what it misses.
- [ ] Why the eval numbers here are not comparable to 0.920 on EnronQA.
- [ ] Run it live: patient-vs-admin salary query, a code-switch query,
      `/lexicon`, `/audit/verify`, `pytest`, eval and attack scripts.

## Project layout

```
app/main.py             FastAPI endpoints (/health, /search, /lexicon, /audit/verify)
app/retrieval.py        BM25 + TF-IDF + RRF, policy-before-search
app/lexicon.py          synonym/abbreviation/code-switch expansion table
app/redaction.py        PII redaction
app/audit.py            SHA-256 hash-chained audit log + head anchor
app/schemas.py          Pydantic request/response models
data/corpus.json        20 fictional clinic/HR documents with role tags
data/eval_queries.json  20 original + 16 hard synthetic labelled queries
scripts/evaluate.py     Recall@5/MRR off-vs-on, latency p50/p95, scaling
scripts/attack_eval.py  privacy attack suite (membership inference, canaries, tamper)
tests/test_api.py       policy leakage, redaction, ranking, audit, validation
tests/test_privacy_attacks.py  differential unobservability, canary, tamper tests
tests/test_expansion.py lexicon symmetry, access, eval-subset tests
```
