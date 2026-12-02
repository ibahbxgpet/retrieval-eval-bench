"""Split determinism and digest stability."""

from evalbench.data import Query, split_digest, split_queries


def _queries(n: int) -> list[Query]:
    return [Query(f"q{i:02d}", f"query {i}") for i in range(n)]


def test_split_is_identical_for_identical_inputs():
    first = split_queries(_queries(10), 0.3, 7)
    second = split_queries(list(reversed(_queries(10))), 0.3, 7)
    assert [q.query_id for q in first[1]] == [q.query_id for q in second[1]]


def test_split_changes_with_seed():
    _, seed_a = split_queries(_queries(20), 0.3, 1)
    _, seed_b = split_queries(_queries(20), 0.3, 2)
    assert [q.query_id for q in seed_a] != [q.query_id for q in seed_b]


def test_digest_is_order_insensitive():
    assert split_digest(["q2", "q1"]) == split_digest(["q1", "q2"])
    assert split_digest(["q1"]) != split_digest(["q2"])
