"""Lexical (keyword) retrieval with BM25.

Semantic embeddings are great at paraphrase ("car" ~ "automobile") but can miss
exact, rare tokens — names, error codes, API symbols — that a user often types
verbatim. BM25 is the classic lexical counterweight: it scores documents by term
frequency, dampened by document length and by how common each term is across the
corpus (inverse document frequency).

Combining BM25 with semantic search (see :mod:`ragkit.retriever`'s
``HybridRetriever``) reliably beats either one alone.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import List, Sequence, Tuple

from .chunking import Chunk
from .embeddings import tokenize


class BM25Index:
    """An in-memory BM25 index over a list of chunks.

    Parameters ``k1`` and ``b`` are the standard BM25 knobs: ``k1`` controls how
    quickly term-frequency saturates, ``b`` how strongly long documents are
    penalized. The Okapi defaults (1.5, 0.75) are sensible for most corpora.
    """

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: List[Chunk] = list(chunks)
        self._docs: List[List[str]] = [tokenize(c.text) for c in self._chunks]
        self._doc_len: List[int] = [len(d) for d in self._docs]
        self._avgdl: float = (sum(self._doc_len) / len(self._docs)) if self._docs else 0.0
        self._tf: List[Counter] = [Counter(d) for d in self._docs]
        self._idf = self._compute_idf()

    def __len__(self) -> int:
        return len(self._chunks)

    def scores(self, query: str) -> List[float]:
        """Return a BM25 score per chunk, aligned to the index order."""
        terms = tokenize(query)
        out = [0.0] * len(self._chunks)
        if not terms or self._avgdl == 0.0:
            return out
        for i, tf in enumerate(self._tf):
            dl = self._doc_len[i]
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                score += idf * (freq * (self.k1 + 1)) / denom
            out[i] = score
        return out

    def search(self, query: str, top_k: int = 4) -> List[Tuple[Chunk, float]]:
        """Return the ``top_k`` highest-scoring chunks as ``(chunk, score)`` pairs."""
        if len(self) == 0:
            return []
        scores = self.scores(query)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        k = min(top_k, len(self._chunks))
        return [(self._chunks[i], scores[i]) for i in order[:k]]

    def _compute_idf(self) -> dict[str, float]:
        df: Counter = Counter()
        for doc in self._docs:
            for term in set(doc):
                df[term] += 1
        n = len(self._docs)
        # BM25's "plus-half" idf; the +1 inside the log keeps it non-negative.
        return {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
