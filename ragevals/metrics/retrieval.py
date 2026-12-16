"""Classic ranked-retrieval metrics, computed at the *document* level.

Several chunks can come from one document, so the ranked chunk list is collapsed to a
ranked list of unique document ids (first occurrence wins) before scoring.
"""
from __future__ import annotations

import math


def dedupe_docs(doc_ids: list[str]) -> list[str]:
    seen, out = set(), []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def hit_rate_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(any(d in relevant for d in ranked[:k]))


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top = ranked[:k]
    return sum(d in relevant for d in top) / k if k else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_scores(ranked_doc_ids: list[str], relevant: list[str], k: int) -> dict:
    ranked = dedupe_docs(ranked_doc_ids)
    rel = set(relevant)
    return {
        f"hit@{k}": hit_rate_at_k(ranked, rel, k),
        f"recall@{k}": recall_at_k(ranked, rel, k),
        f"precision@{k}": precision_at_k(ranked, rel, k),
        "mrr": reciprocal_rank(ranked, rel),
        f"ndcg@{k}": ndcg_at_k(ranked, rel, k),
    }
