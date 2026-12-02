"""Reference retrieval indexes: BM25 and a hashed bag-of-words baseline."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

from .data import Document

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Okapi BM25 with raw term frequencies and length normalisation.

    Slow brute force on purpose: at harness scale the cost is irrelevant and
    the implementation stays auditable.
    """

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        if not docs:
            raise ValueError("empty corpus")
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(f"{d.title} {d.text}") for d in docs]
        self.lengths = [len(toks) for toks in self.tokens]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) or 1.0
        doc_freq: Counter[str] = Counter()
        for toks in self.tokens:
            doc_freq.update(set(toks))
        total = len(docs)
        self.idf = {term: math.log(1.0 + (total - freq + 0.5) / (freq + 0.5))
                    for term, freq in doc_freq.items()}

    def score(self, query: str, doc_index: int) -> float:
        counts = Counter(self.tokens[doc_index])
        norm = self.k1 * (1.0 - self.b + self.b * self.lengths[doc_index] / self.avgdl)
        total = 0.0
        for term in tokenize(query):
            freq = counts.get(term)
            if not freq:
                continue
            total += self.idf.get(term, 0.0) * freq * (self.k1 + 1.0) / (freq + norm)
        return total

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scored = [(self.doc_id_rank(i), self.score(query, i), self.docs[i].doc_id)
                  for i in range(len(self.docs))]
        scored.sort(key=lambda row: (-row[1], row[2]))
        return [(doc_id, score) for _, score, doc_id in scored[:k] if score > 0.0]

    @staticmethod
    def doc_id_rank(index: int) -> int:
        return index


class HashingIndex:
    """Sparse hashed unigram/bigram TF vectors, ranked by cosine similarity.

    No vocabulary, no downloads: useful as a deterministic floor, not a model.
    """

    def __init__(self, docs: list[Document], dim: int = 4096) -> None:
        if not docs:
            raise ValueError("empty corpus")
        self.docs = docs
        self.dim = dim
        matrix = np.zeros((len(docs), dim), dtype=np.float32)
        for row, doc in enumerate(docs):
            matrix[row] = self._vector(f"{doc.title} {doc.text}")
        self.matrix = matrix

    def _vector(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vec = np.zeros(self.dim, dtype=np.float32)
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest, "little") % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self.matrix @ self._vector(query)
        order = sorted(range(len(self.docs)), key=lambda i: (-scores[i], self.docs[i].doc_id))
        return [(self.docs[i].doc_id, float(scores[i])) for i in order[:k] if scores[i] > 0.0]


SYSTEMS = {"bm25": BM25Index, "hashing": HashingIndex}
