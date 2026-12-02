"""Metric definitions pinned by hand-computed values."""

import math

import pytest

from evalbench.metrics import evaluate, mrr_at_k, ndcg_at_k, recall_at_k

RELEVANT = {"a", "c"}


def test_recall_counts_retrieved_relevant_over_relevant():
    assert recall_at_k(["a", "b"], RELEVANT, 2) == 0.5
    assert recall_at_k(["a", "c", "b"], RELEVANT, 3) == 1.0


def test_recall_respects_cutoff():
    assert recall_at_k(["b", "a", "c"], RELEVANT, 1) == 0.0


def test_recall_without_relevant_documents_is_an_error():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 3)


def test_mrr_uses_first_relevant_rank():
    assert mrr_at_k(["b", "a"], RELEVANT, 10) == 0.5
    assert mrr_at_k(["a"], RELEVANT, 1) == 1.0
    assert mrr_at_k(["b", "c"], RELEVANT, 1) == 0.0


def test_ndcg_matches_hand_computation():
    # dcg = 1/log2(2) + 1/log2(4); ideal over two relevant docs = 1 + 1/log2(3)
    expected = (1.0 + 0.5) / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c"], RELEVANT, 3) == pytest.approx(expected)


def test_evaluate_averages_only_over_queries_with_qrels():
    rankings = {"q1": ["a"], "q2": ["x"], "q3": ["c"]}
    qrels = {"q1": {"a": 1}, "q2": {}, "q3": {"c": 1}}
    metrics = evaluate(rankings, qrels, (1, 2))
    assert metrics == {"recall@1": 1.0, "mrr@1": 1.0, "ndcg@1": 1.0,
                       "recall@2": 1.0, "mrr@2": 1.0, "ndcg@2": 1.0}
