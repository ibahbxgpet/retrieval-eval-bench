"""CLI entry point: run an evaluation and emit a reproducible artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import load_corpus, load_qrels, load_queries, split_digest, split_queries
from .index import SYSTEMS
from .metrics import evaluate, per_query_scores
from .report import render_table
from .stats import bootstrap_ci

REQUIRED_FILES = ("corpus.jsonl", "queries.jsonl", "qrels.jsonl")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evalbench.run", description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=("test", "dev", "all"))
    parser.add_argument("--dev-ratio", default=0.33, type=float)
    parser.add_argument("--seed", default=13, type=int)
    parser.add_argument("--k", default="1,5,10", help="comma-separated cutoffs")
    parser.add_argument("--system", default="bm25", choices=sorted(SYSTEMS))
    parser.add_argument("--limit", type=int, default=0, help="use the first N test queries")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N",
                        help="attach percentile bootstrap intervals from N resamples")
    parser.add_argument("--report", type=Path, help="write a markdown table with intervals")
    parser.add_argument("--out", type=Path, help="artifact path (default: stdout)")
    parser.add_argument("--verify", type=Path, help="replay an artifact and compare")
    return parser


def run(config: dict) -> dict:
    dataset = Path(config["dataset"]).resolve()
    missing = [name for name in REQUIRED_FILES if not (dataset / name).is_file()]
    if missing:
        raise SystemExit(f"{dataset}: missing {', '.join(missing)}")

    corpus = load_corpus(dataset / "corpus.jsonl")
    queries = load_queries(dataset / "queries.jsonl")
    qrels = load_qrels(dataset / "qrels.jsonl")

    if config["split"] == "all":
        selected = queries
    else:
        dev, test = split_queries(queries, config["dev_ratio"], config["seed"])
        selected = dev if config["split"] == "dev" else test
    if config["limit"]:
        selected = selected[: config["limit"]]
        if not selected:
            raise SystemExit("--limit selected no queries")

    index = SYSTEMS[config["system"]](corpus)
    ks = tuple(sorted(set(config["ks"])))
    rankings = {q.query_id: [doc for doc, _ in index.search(q.text, max(ks))] for q in selected}
    metrics = evaluate(rankings, qrels, ks)

    artifact = {
        "config": {**config, "ks": list(ks)},
        "split_digest": split_digest([q.query_id for q in selected]),
        "metrics": metrics,
        "rankings": rankings,
    }
    resamples = int(config.get("bootstrap") or 0)
    if resamples:
        per_query = per_query_scores(rankings, qrels, ks)
        artifact["bootstrap"] = resamples
        artifact["ci"] = {
            name: [round(edge, 4) for edge in bootstrap_ci(list(scores.values()),
                                                           n_boot=resamples,
                                                           seed=config["seed"])]
            for name, scores in per_query.items()
        }
    return artifact


def load_config(path: Path) -> dict:
    stored = json.loads(path.read_text(encoding="utf-8"))["config"]
    stored.pop("dataset", None)
    return stored


def verify(artifact_path: Path, dataset: Path) -> int:
    stored = json.loads(artifact_path.read_text(encoding="utf-8"))
    config = load_config(artifact_path)
    fresh = run({**config, "dataset": str(dataset)})
    problems = []
    if fresh["split_digest"] != stored["split_digest"]:
        problems.append("split digest differs")
    for name, value in stored["metrics"].items():
        if fresh["metrics"].get(name) != value:
            problems.append(f"{name}: {value} != {fresh['metrics'].get(name)}")
    if problems:
        print(f"FAIL {artifact_path}: " + "; ".join(problems))
        return 1
    print(f"reproduced {artifact_path} ({len(stored['metrics'])} metrics)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify:
        return verify(args.verify, args.dataset)
    if not args.out:
        raise SystemExit("--out is required unless --verify is given")
    if args.report and not args.bootstrap:
        raise SystemExit("--report needs --bootstrap N")

    config = {
        "dataset": str(args.dataset.resolve()),
        "split": args.split,
        "dev_ratio": args.dev_ratio,
        "seed": args.seed,
        "system": args.system,
        "limit": args.limit,
        "bootstrap": args.bootstrap,
        "ks": [int(k) for k in args.k.split(",") if k.strip()],
    }
    artifact = run(config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"{args.out}: " + " ".join(f"{k}={v}" for k, v in artifact["metrics"].items()))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_table(artifact), encoding="utf-8")
        print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
