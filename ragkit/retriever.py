"""Retrieval: turn a question into the most relevant chunks.

The retriever is a thin coordinator that embeds the query with the *same*
embedder used at indexing time and asks the vector store for the nearest chunks.
Keeping it separate from the store makes it easy to layer on re-ranking, query
expansion or hybrid search later without touching storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .chunking import Chunk
from .embeddings import Embedder
from .vectorstore import VectorStore


@dataclass
class RetrievedChunk:
    """A chunk returned from retrieval, with its similarity score."""

    chunk: Chunk
    score: float


class Retriever:
    """Embed a query and fetch the closest chunks from a :class:`VectorStore`."""

    def __init__(self, store: VectorStore, embedder: Embedder, *, top_k: int = 4) -> None:
        if embedder.dim != store.dim:
            raise ValueError(
                f"Embedder dim ({embedder.dim}) does not match store dim ({store.dim}). "
                "The query must be embedded with the same backend used to build the index."
            )
        self._store = store
        self._embedder = embedder
        self.top_k = top_k

    def retrieve(self, query: str, *, top_k: int | None = None) -> List[RetrievedChunk]:
        """Return the most relevant chunks for ``query``."""
        if not query.strip():
            raise ValueError("query must not be empty")
        k = top_k if top_k is not None else self.top_k
        query_vec = self._embedder.embed([query])[0]
        hits = self._store.search(query_vec, top_k=k)
        return [RetrievedChunk(chunk=chunk, score=score) for chunk, score in hits]
