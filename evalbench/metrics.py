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
    usable = [qid for qid in sorted(rankings) if qrels.get(qid)]
    if not usable:
        raise ValueError("no query in the rankings has qrels")
    metrics: dict[str, float] = {}
    for k in ks:
        for name, fn in (("recall", recall_at_k), ("mrr", mrr_at_k), ("ndcg", ndcg_at_k)):
            scores = [fn(rankings[qid], set(qrels[qid]), k) for qid in usable]
            metrics[f"{name}@{k}"] = sum(scores) / len(scores)
    return {key: round(value, 4) for key, value in metrics.items()}
