"""Retrieval evaluation: Recall@5 + MRR@5, expansion on/off, latency, scaling.

Run from the project root:  python -m scripts.evaluate [--no-scaling]

What this measures, honestly:
- 20 original + 16 hard (paraphrase / abbreviation / romanised
  Kannada-Hindi code-switch) hand-labelled synthetic queries over 20
  fictional documents. Subsets are reported separately; the hard subset
  includes 3 queries whose spellings are deliberately NOT in the lexicon,
  and they miss -- that is the point of including them.
- Expansion OFF vs ON with everything else identical, so the lexicon's
  effect is isolated. The same author wrote lexicon and hard queries, so
  the hard-subset gain is an upper bound for seen vocabulary, not proof
  of generalisation.
- Latency (p50/p95) on this machine, plus a synthetic scaling run:
  the corpus duplicated to 200 / 1,000 / 2,000 documents (perturbed ids,
  a copy-marker token appended). Duplicates make IDF/TF statistics
  unrealistic -- this measures compute cost of policy-filter + scoring,
  not retrieval quality at scale. TF-IDF is refit per query over the
  allowed subset (by design, for privacy), which dominates latency.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from app.main import load_retriever
from app.retrieval import Document, HybridRetriever

BASE_DIR = Path(__file__).resolve().parent.parent
K = 5


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = K) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & set(relevant_ids)) / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str], k: int = K) -> float:
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (values need not be sorted)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * pct // 100))  # ceil
    return ordered[min(rank, len(ordered)) - 1]


def evaluate(retriever: HybridRetriever, eval_set: list[dict], expand: bool) -> dict:
    """Per-subset Recall@5 / MRR@5 plus the list of misses."""
    subsets: dict[str, list[dict]] = {}
    for item in eval_set:
        subsets.setdefault(item.get("subset", "original"), []).append(item)
    subsets["all"] = eval_set
    out = {}
    for name, items in subsets.items():
        recalls, rrs, misses = [], [], []
        for item in items:
            ids = [r.document.id for r in retriever.search(
                item["query"], role=item["role"], top_k=K, use_expansion=expand)]
            recalls.append(recall_at_k(ids, item["relevant_ids"]))
            rrs.append(reciprocal_rank(ids, item["relevant_ids"]))
            if recalls[-1] < 1.0:
                misses.append(item["query"])
        out[name] = {
            "n": len(items),
            "recall": statistics.fmean(recalls),
            "mrr": statistics.fmean(rrs),
            "misses": misses,
        }
    return out


def latency_ms(retriever: HybridRetriever, eval_set: list[dict], reps: int) -> list[float]:
    """Per-query wall time over `reps` passes (one warm-up pass first)."""
    for item in eval_set:  # warm-up: imports/caches, not measured
        retriever.search(item["query"], role=item["role"], top_k=K)
    samples = []
    for _ in range(reps):
        for item in eval_set:
            start = time.perf_counter()
            retriever.search(item["query"], role=item["role"], top_k=K)
            samples.append((time.perf_counter() - start) * 1000)
    return samples


def scaled_retriever(base: HybridRetriever, target_size: int) -> HybridRetriever:
    """Duplicate the corpus to `target_size` docs with perturbed ids/text."""
    docs: list[Document] = []
    copy_no = 0
    while len(docs) < target_size:
        for doc in base.documents:
            if len(docs) >= target_size:
                break
            if copy_no == 0:
                docs.append(doc)
            else:
                docs.append(Document(
                    id=f"{doc.id}-copy{copy_no}",
                    title=doc.title,
                    allowed_roles=list(doc.allowed_roles),
                    text=f"{doc.text} copy{copy_no}",
                ))
        copy_no += 1
    return HybridRetriever(docs)


def policy_filter_ms(retriever: HybridRetriever, role: str, reps: int = 200) -> float:
    """Mean cost of the policy filter alone (allowed_documents)."""
    start = time.perf_counter()
    for _ in range(reps):
        retriever.allowed_documents(role)
    return (time.perf_counter() - start) * 1000 / reps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-scaling", action="store_true",
                        help="skip the 200/1000/2000-doc latency scaling run")
    args = parser.parse_args()

    retriever = load_retriever()
    eval_set = json.loads((BASE_DIR / "data" / "eval_queries.json").read_text())["queries"]
    print(f"Corpus: {len(retriever.documents)} fictional documents; "
          f"queries: {len(eval_set)} synthetic labelled "
          f"({sum(q['subset']=='original' for q in eval_set)} original + "
          f"{sum(q['subset']=='hard' for q in eval_set)} hard)\n")

    results = {expand: evaluate(retriever, eval_set, expand) for expand in (False, True)}
    print(f"{'subset':<10} {'n':>3}  {'Recall@5 off':>12} {'Recall@5 on':>11}  "
          f"{'MRR@5 off':>9} {'MRR@5 on':>8}")
    for subset in ("original", "hard", "all"):
        off, on = results[False][subset], results[True][subset]
        print(f"{subset:<10} {off['n']:>3}  {off['recall']:>12.3f} {on['recall']:>11.3f}  "
              f"{off['mrr']:>9.3f} {on['mrr']:>8.3f}")
    for expand, label in ((False, "OFF"), (True, "ON")):
        misses = results[expand]["all"]["misses"]
        print(f"\nMisses with expansion {label} ({len(misses)}):")
        for q in misses:
            print(f"  MISS {q!r}")

    samples = latency_ms(retriever, eval_set, reps=10)
    print(f"\nLatency at {len(retriever.documents)} docs "
          f"({len(samples)} query runs, this machine): "
          f"p50={percentile(samples, 50):.2f} ms  p95={percentile(samples, 95):.2f} ms  "
          f"mean={statistics.fmean(samples):.2f} ms")

    if not args.no_scaling:
        probe = eval_set[::4]  # 9 mixed-role queries keep the big runs bounded
        print(f"\nScaling (synthetic duplicates, perturbed ids; {len(probe)} probe "
              f"queries x 3 reps; quality not measured at scale):")
        print(f"{'docs':>6} {'allowed(patient)':>16} {'policy filter':>14} "
              f"{'search p50':>11} {'search p95':>11}")
        for size in (20, 200, 1000, 2000):
            scaled = retriever if size == len(retriever.documents) else scaled_retriever(retriever, size)
            allowed = len(scaled.allowed_documents("patient"))
            filt = policy_filter_ms(scaled, "patient")
            lat = latency_ms(scaled, probe, reps=3)
            print(f"{size:>6} {allowed:>16} {filt:>11.3f} ms "
                  f"{percentile(lat, 50):>8.2f} ms {percentile(lat, 95):>8.2f} ms")
        print("Policy filtering is a linear scan and stays sub-millisecond; "
              "search latency is dominated by refitting TF-IDF per query over "
              "the allowed subset (the privacy-preserving choice -- IDF never "
              "sees restricted documents). A production system would precompute "
              "per-role indexes instead.")


if __name__ == "__main__":
    main()
