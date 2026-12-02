"""Retrieval metrics over ranked lists with binary graded relevance."""

from __future__ import annotations

import math

Rankings = dict[str, list[str]]
Qrels = dict[str, dict[str, int]]


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("query without relevant documents")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    gains = [1.0 if doc_id in relevant else 0.0 for doc_id in ranked[:k]]
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate(rankings: Rankings, qrels: Qrels, ks: tuple[int, ...]) -> dict[str, float]:
    """Mean metrics over queries that have at least one relevant document."""
    per_query = per_query_scores(rankings, qrels, ks)
    return {name: round(sum(scores.values()) / len(scores), 4)
            for name, scores in per_query.items()}


def per_query_scores(rankings: Rankings, qrels: Qrels, ks: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """Unaggregated scores keyed by metric then query, for interval estimation."""
    usable = [qid for qid in sorted(rankings) if qrels.get(qid)]
    if not usable:
        raise ValueError("no query in the rankings has qrels")
    scores: dict[str, dict[str, float]] = {}
    for k in ks:
        for name, fn in (("recall", recall_at_k), ("mrr", mrr_at_k), ("ndcg", ndcg_at_k)):
            scores[f"{name}@{k}"] = {qid: fn(rankings[qid], set(qrels[qid]), k) for qid in usable}
    return scores
