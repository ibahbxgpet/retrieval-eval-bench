"""Bootstrap confidence intervals and paired permutation tests over per-query scores.

All randomness is seeded and local; the same inputs and seed reproduce the same
interval. These are interval estimates for a fixed query set, not population
inference.
"""

from __future__ import annotations

import random
from statistics import mean


def _percentile(ordered: list[float], q: float) -> float:
    if not ordered:
        raise ValueError("empty sample")
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-query scores."""
    if len(values) < 2:
        raise ValueError("need at least two queries for an interval")
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        resample = [values[rng.randrange(len(values))] for _ in values]
        samples.append(mean(resample))
    samples.sort()
    return _percentile(samples, alpha / 2), _percentile(samples, 1 - alpha / 2)


def paired_delta(baseline: list[float], candidate: list[float], n_boot: int = 2000,
                 seed: int = 0) -> tuple[float, float]:
    """Observed mean delta and one-sided sign-flip p-value for candidate > baseline."""
    if len(baseline) != len(candidate):
        raise ValueError("paired samples must have equal length")
    deltas = [c - b for b, c in zip(baseline, candidate)]
    observed = mean(deltas)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_boot):
        flipped = [d if rng.random() < 0.5 else -d for d in deltas]
        if mean(flipped) >= observed:
            extreme += 1
    return observed, (extreme + 1) / (n_boot + 1)
