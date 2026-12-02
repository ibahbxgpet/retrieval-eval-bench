"""Bootstrap interval and permutation-test invariants."""

import pytest

from evalbench.stats import bootstrap_ci, paired_delta


def test_constant_sample_has_degenerate_interval():
    assert bootstrap_ci([0.5, 0.5, 0.5], seed=3) == (0.5, 0.5)


def test_interval_is_reproducible_for_a_seed():
    values = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    assert bootstrap_ci(values, seed=11) == bootstrap_ci(values, seed=11)


def test_interval_brackets_the_mean():
    values = [0.0, 0.5, 1.0, 0.5, 0.0, 1.0]
    low, high = bootstrap_ci(values, seed=5)
    assert low <= sum(values) / len(values) <= high


def test_single_query_is_an_error():
    with pytest.raises(ValueError):
        bootstrap_ci([1.0])


def test_paired_delta_detects_a_clear_improvement():
    baseline = [0.0] * 8
    candidate = [1.0] * 8
    delta, p_value = paired_delta(baseline, candidate, seed=2)
    assert delta == 1.0
    assert p_value < 0.1


def test_paired_delta_is_near_zero_for_identical_systems():
    scores = [1.0, 0.0, 1.0, 1.0, 0.0]
    delta, _ = paired_delta(scores, scores, seed=4)
    assert delta == 0.0


def test_unpaired_lengths_are_rejected():
    with pytest.raises(ValueError):
        paired_delta([1.0], [1.0, 0.0])
