"""Hybrid retrieval: BM25 + TF-IDF, fused with Reciprocal Rank Fusion.

The key privacy design point, inherited from the capstone HP-RAG:
access policy is enforced BEFORE search. Documents the caller's role may
not see are removed from the candidate set first, and both rankers (and
their IDF statistics) are computed only over the allowed subset -- a
restricted document cannot influence ranking, scores, or result counts.

TF-IDF stands in for dense embeddings in this mini version. The `search`
interface is the seam where a FAISS + embedding model would swap in.

Query/document vocabulary gap is partly closed by the transparent lexicon
in `app/lexicon.py` (synonyms, abbreviations, romanised Kannada/Hindi
code-switch terms), applied symmetrically to documents and queries AFTER
the policy filter -- expansion only ever sees the allowed subset, so it
cannot reintroduce a restricted document or its term statistics.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from app.lexicon import expand_tokens, expansion_terms
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKEN_RE = re.compile(r"[a-z0-9]+")
RRF_K = 60  # standard Reciprocal Rank Fusion constant


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Document:
    id: str
    title: str
    allowed_roles: list[str]
    text: str
    tokens: list[str] = field(default_factory=list)
    expanded_tokens: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = tokenize(f"{self.title} {self.text}")
        if not self.expanded_tokens:
            self.expanded_tokens = expand_tokens(self.tokens)


@dataclass
class SearchResult:
    document: Document
    score: float  # fused RRF score
    bm25_rank: int | None
    tfidf_rank: int | None


def _bm25_scores(query_tokens: list[str], doc_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Okapi BM25 over `doc_tokens` only (the policy-allowed subset)."""
    n = len(doc_tokens)
    if n == 0:
        return []
    avg_len = sum(len(t) for t in doc_tokens) / n or 1.0
    doc_freq = Counter()
    for tokens in doc_tokens:
        doc_freq.update(set(tokens))
    scores = []
    for tokens in doc_tokens:
        term_freq = Counter(tokens)
        score = 0.0
        for term in query_tokens:
            if term not in term_freq:
                continue
            idf = math.log(1 + (n - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            tf = term_freq[term]
            denom = tf + k1 * (1 - b + b * len(tokens) / avg_len)
            score += idf * tf * (k1 + 1) / denom
        scores.append(score)
    return scores


def _tfidf_scores(query: str, texts: list[str]) -> list[float]:
    """TF-IDF cosine similarity; vectorizer fit on allowed docs + query only."""
    if not texts:
        return []
    vectorizer = TfidfVectorizer(lowercase=True)
    try:
        matrix = vectorizer.fit_transform(texts + [query])
    except ValueError:  # empty vocabulary (e.g. query of stop chars only)
        return [0.0] * len(texts)
    sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
    return [float(s) for s in sims]


def _ranks(scores: list[float]) -> dict[int, int]:
    """1-based ranks for documents with a positive score, best first."""
    order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
    return {doc_index: rank + 1 for rank, doc_index in enumerate(order)}


class HybridRetriever:
    def __init__(self, documents: list[Document], use_expansion: bool = True) -> None:
        self.documents = documents
        self.use_expansion = use_expansion

    def allowed_documents(self, role: str) -> list[Document]:
        """Policy filter. This runs before any scoring -- see module docstring."""
        return [d for d in self.documents if role in d.allowed_roles]

    def expanded_query_terms(self, query: str) -> list[str]:
        """Lexicon terms this query gains (reported by the API; [] if off)."""
        return expansion_terms(tokenize(query)) if self.use_expansion else []

    def search(
        self, query: str, role: str, top_k: int = 5, use_expansion: bool | None = None
    ) -> list[SearchResult]:
        docs = self.allowed_documents(role)
        if not docs or not query.strip():
            return []
        expand = self.use_expansion if use_expansion is None else use_expansion
        query_tokens = tokenize(query)
        if expand:
            query_tokens = expand_tokens(query_tokens)
            doc_tokens = [d.expanded_tokens for d in docs]
        else:
            doc_tokens = [d.tokens for d in docs]
        bm25_rank = _ranks(_bm25_scores(query_tokens, doc_tokens))
        # TF-IDF sees the same token lists, rejoined, so both rankers share
        # exactly one tokenisation + expansion view of the allowed subset.
        tfidf_rank = _ranks(
            _tfidf_scores(" ".join(query_tokens), [" ".join(t) for t in doc_tokens])
        )

        fused: dict[int, float] = {}
        for ranks in (bm25_rank, tfidf_rank):
            for doc_index, rank in ranks.items():
                fused[doc_index] = fused.get(doc_index, 0.0) + 1.0 / (RRF_K + rank)

        best = sorted(fused.items(), key=lambda item: -item[1])[:top_k]
        return [
            SearchResult(
                document=docs[i],
                score=round(score, 6),
                bm25_rank=bm25_rank.get(i),
                tfidf_rank=tfidf_rank.get(i),
            )
            for i, score in best
        ]
