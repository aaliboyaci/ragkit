"""A minimal, file-backed vector store.

Vectors are kept in a single contiguous NumPy matrix and chunk payloads in a
parallel list. Similarity search is an exact, brute-force cosine search — for the
document counts this library targets (hundreds to low thousands of chunks) that is
fast, simple, and free of external services.

Persistence is two files: ``<name>.npz`` for the matrix and ``<name>.json`` for the
chunk payloads and metadata.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from .chunking import Chunk


class VectorStore:
    """In-memory vector store with brute-force cosine search and disk persistence."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors = np.empty((0, dim), dtype=np.float32)
        self._chunks: List[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> List[Chunk]:
        return list(self._chunks)

    def add(self, vectors: np.ndarray, chunks: Sequence[Chunk]) -> None:
        """Append a batch of vectors and their chunks."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(
                f"Expected vectors of shape (n, {self.dim}), got {vectors.shape}"
            )
        if vectors.shape[0] != len(chunks):
            raise ValueError("Number of vectors and chunks must match")
        self._vectors = np.vstack([self._vectors, vectors]) if len(self) else vectors
        self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> List[Tuple[Chunk, float]]:
        """Return the ``top_k`` most similar chunks as ``(chunk, score)`` pairs."""
        if len(self) == 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        scores = self._vectors @ query
        k = min(top_k, len(self))
        # argpartition for the top-k, then sort just those by score descending.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self._chunks[i], float(scores[i])) for i in top_idx]

    def save(self, path: str | Path) -> None:
        """Persist the store to ``<path>.npz`` + ``<path>.json``."""
        base = Path(path)
        base.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(base.with_suffix(".npz"), vectors=self._vectors)
        payload = {
            "dim": self.dim,
            "chunks": [asdict(c) for c in self._chunks],
        }
        base.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        """Load a store previously written by :meth:`save`."""
        base = Path(path)
        meta = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        store = cls(dim=int(meta["dim"]))
        with np.load(base.with_suffix(".npz")) as data:
            vectors = data["vectors"].astype(np.float32)
        chunks = [Chunk(**c) for c in meta["chunks"]]
        if len(chunks):
            store.add(vectors, chunks)
        return store
