# retrieval-eval-bench

A small, reproducible evaluation harness for retrieval models. Most published
retrieval numbers are not comparable: splits drift, preprocessing changes, and
seed-dependent tie-breaking is left undocumented. This harness fixes one
dataset format, one splitting rule, and one artifact schema so a run can be
replayed byte-for-byte from its config.

It is deliberately unambitious about modeling (BM25 is the reference system,
a hashed bag-of-words index the offline floor) and opinionated about
measurement: every number ships with the seed, the split digest, and the
per-query rankings that produced it.

## Install

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+, NumPy only, no downloads. The optional PyTorch path is not
implemented in the base harness.

## Usage

```sh
python -m evalbench.run --dataset examples/toy --split test --seed 13 \
    --k 1,5,10 --out runs/bm25-toy.json
```

`--dataset` must contain `corpus.jsonl`, `queries.jsonl`, and `qrels.jsonl`
(see `examples/toy/`). The run writes a JSON artifact:

```json
{
  "config": {"dataset": "examples/toy", "split": "test", "seed": 13, "system": "bm25", "ks": [1, 5, 10]},
  "split_digest": "2af7b1ad519276e68a8abb1a6ce9b902d73f691ea73087bc18c4b4b4fdd2d63f",
  "metrics": {"recall@5": 1.0, "mrr@5": 1.0, "ndcg@5": 1.0},
  "rankings": {"q2": ["d2", "d7", "d9"]}
}
```

Re-running with the same config must reproduce `split_digest` and every metric.
`python -m evalbench.run --verify runs/bm25-toy.json` checks that for you.

### Results

Toy dataset, BM25 (k1=1.5, b=0.75), seed 13:

| system | recall@1 | recall@5 | mrr@10 |
| --- | --- | --- | --- |
| BM25 | 0.8750 | 1.0000 | 1.0000 |
| hashing baseline | 0.8750 | 1.0000 | 1.0000 |

The toy set is small and nearly separable: both systems find every relevant
document by rank 5, and only the two-relevant-document query (`q6`) costs
BM25 recall@1. Replace these rows with your own runs; artifacts land in
`runs/`, which is gitignored.

### Confidence intervals

```sh
python -m evalbench.run --dataset examples/toy --seed 13 --k 5 \
    --bootstrap 2000 --out runs/ci.json --report runs/ci.md
```

`--bootstrap N` resamples per-query scores N times with a seeded RNG and stores
a 95% percentile interval per metric under `ci` in the artifact. `--report`
renders a markdown table from the same artifact. With four test queries the
intervals are wide; treat them as a variance signal, not a verdict.

For a paired comparison, `evalbench.stats.paired_delta` runs a sign-flip
permutation test over the same per-query scores.

## Layout

```
evalbench/data.py        JSONL loading, stable splits, split digests
evalbench/index.py       BM25 reference index, hashed bag-of-words floor
evalbench/metrics.py     recall@k, MRR@k, nDCG@k, per-query extraction
evalbench/stats.py       bootstrap intervals, paired permutation test
evalbench/report.py      markdown table renderer
evalbench/run.py         CLI: evaluate, verify, write artifact
examples/toy/            twelve-document toy dataset
tests/                   metric and split invariants
```

## Method notes

BM25 follows Robertson and Zaragoza, *The Probabilistic Relevance Framework:
BM25 and Beyond* (2009). Dataset format and the split/metric conventions follow
BEIR (Thakur et al., 2021), minus the download machinery.

Splits are computed from a seeded permutation of query IDs sorted before
shuffling, so the dev/test assignment depends only on `(dataset, seed,
dev_ratio)`. The digest is a SHA-256 over the sorted test IDs and is written to
every artifact.

## Limitations

- Brute-force scoring: fine at toy scale, linear in corpus size.
- BM25 without stemming or stopword handling; tokenization is lowercase and
  alphanumeric-only.
- Single-relevance-level qrels (binary), so graded nDCG needs a qrels extension.
- Intervals are percentile bootstrap over the evaluated queries only; with a
  handful of queries they are wide and not population estimates.

## License

MIT, 2026, Sofia Rossi.
