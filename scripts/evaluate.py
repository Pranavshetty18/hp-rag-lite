"""Measure Recall@5 on the small hand-labelled synthetic query set.

Run from the project root:  python -m scripts.evaluate

This is a mini benchmark over 20 fictional documents. It is NOT comparable
to the capstone HP-RAG result (Recall@5 0.920 on 20,000 EnronQA emails) --
it only checks that this rebuild's retrieval behaves sensibly.
"""

import json
from pathlib import Path

from app.main import load_retriever

BASE_DIR = Path(__file__).resolve().parent.parent
K = 5


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = K) -> float:
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & set(relevant_ids))
    return hits / len(relevant_ids)


def main() -> None:
    retriever = load_retriever()
    eval_set = json.loads((BASE_DIR / "data" / "eval_queries.json").read_text())["queries"]
    scores = []
    for item in eval_set:
        results = retriever.search(item["query"], role=item["role"], top_k=K)
        retrieved = [r.document.id for r in results]
        score = recall_at_k(retrieved, item["relevant_ids"])
        scores.append(score)
        mark = "OK " if score == 1.0 else "MISS"
        print(f"{mark} role={item['role']:<9} recall@{K}={score:.2f}  q={item['query']!r}  top={retrieved[:3]}")
    mean = sum(scores) / len(scores)
    print(f"\nRecall@{K} = {mean:.3f} over {len(scores)} synthetic labelled queries "
          f"({len(retriever.documents)} fictional documents). Mini benchmark only.")


if __name__ == "__main__":
    main()
