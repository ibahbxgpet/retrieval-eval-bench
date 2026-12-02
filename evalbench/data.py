"""Deterministic dataset loading, seeded query splits, and split digests."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    title: str = ""


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: {exc.msg}") from exc
    return rows


def _unique(ids: list[str], what: str) -> None:
    seen = set()
    for item in ids:
        if item in seen:
            raise ValueError(f"duplicate {what} id: {item}")
        seen.add(item)


def load_corpus(path: Path) -> list[Document]:
    docs = [Document(str(r["doc_id"]), str(r["text"]), str(r.get("title", "")))
            for r in _read_jsonl(path)]
    if not docs:
        raise ValueError(f"{path}: empty corpus")
    _unique([d.doc_id for d in docs], "document")
    return docs


def load_queries(path: Path) -> list[Query]:
    queries = [Query(str(r["query_id"]), str(r["text"])) for r in _read_jsonl(path)]
    if not queries:
        raise ValueError(f"{path}: empty query set")
    _unique([q.query_id for q in queries], "query")
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for row in _read_jsonl(path):
        grade = int(row.get("grade", 1))
        qrels.setdefault(str(row["query_id"]), {})[str(row["doc_id"])] = grade
    return qrels


def split_queries(queries: list[Query], dev_ratio: float, seed: int) -> tuple[list[Query], list[Query]]:
    """Split into (dev, test). Assignment depends only on dataset ids, ratio, and seed."""
    if not 0.0 < dev_ratio < 1.0:
        raise ValueError("dev_ratio must be in (0, 1)")
    ordered = sorted(queries, key=lambda q: q.query_id)
    shuffled = ordered[:]
    random.Random(seed).shuffle(shuffled)
    cut = max(1, round(len(shuffled) * dev_ratio))
    dev_ids = {q.query_id for q in shuffled[:cut]}
    dev = [q for q in ordered if q.query_id in dev_ids]
    test = [q for q in ordered if q.query_id not in dev_ids]
    return dev, test


def split_digest(query_ids: list[str]) -> str:
    """SHA-256 over sorted ids, so reordered ids still reproduce the digest."""
    payload = "\n".join(sorted(query_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
