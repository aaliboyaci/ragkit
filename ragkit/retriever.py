"""Retrieval: turn a question into the most relevant chunks.

Two strategies live here:

``Retriever``
    Pure semantic search — embed the query and ask the vector store for the
    nearest chunks.

``HybridRetriever``
    Fuses semantic search with BM25 lexical search (:mod:`ragkit.lexical`) using
    Reciprocal Rank Fusion (RRF). Semantic search catches paraphrase; lexical
    search catches exact rare tokens. RRF merges the two rankings without needing
    the two score scales to be comparable — it only looks at *rank position*.

Both expose the same ``retrieve(query, top_k=...)`` returning ``RetrievedChunk``s,
so the pipeline can swap between them freely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .chunking import Chunk
from .embeddings import Embedder
from .lexical import BM25Index
from .vectorstore import VectorStore


@dataclass
class RetrievedChunk:
    """A chunk returned from retrieval, with its similarity / fusion score."""

    chunk: Chunk
    score: float


class Retriever:
    """Embed a query and fetch the closest chunks from a :class:`VectorStore`."""

    def __init__(self, store: VectorStore, embedder: Embedder, *, top_k: int = 4) -> None:
        _check_dims(embedder, store)
        self._store = store
        self._embedder = embedder
        self.top_k = top_k

    def retrieve(self, query: str, *, top_k: int | None = None) -> List[RetrievedChunk]:
        """Return the most relevant chunks for ``query``."""
        if not query.strip():
            raise ValueError("query must not be empty")
        k = top_k if top_k is not None else self.top_k
        if len(self._store) == 0:
            return []
        query_vec = self._embedder.embed([query])[0]
        hits = self._store.search(query_vec, top_k=k)
        return [RetrievedChunk(chunk=chunk, score=score) for chunk, score in hits]


class HybridRetriever:
    """Semantic + BM25 retrieval fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        top_k: int = 4,
        rrf_k: int = 60,
    ) -> None:
        _check_dims(embedder, store)
        self._store = store
        self._embedder = embedder
        self.top_k = top_k
        self.rrf_k = rrf_k
        # BM25 is rebuilt lazily whenever the indexed corpus size changes, so the
        # retriever stays correct after add_documents() or load().
        self._bm25: BM25Index | None = None
        self._indexed_n = -1

    def retrieve(self, query: str, *, top_k: int | None = None) -> List[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        k = top_k if top_k is not None else self.top_k
        if len(self._store) == 0:
            return []
        self._ensure_bm25()
        assert self._bm25 is not None

        # Pull a wider candidate pool from each ranker before fusing.
        pool = min(max(k * 5, k), len(self._store))
        query_vec = self._embedder.embed([query])[0]
        vec_hits = self._store.search(query_vec, top_k=pool)
        lex_hits = self._bm25.search(query, top_k=pool)

        fused = self._reciprocal_rank_fusion(vec_hits, lex_hits)
        return [RetrievedChunk(chunk=chunk, score=score) for chunk, score in fused[:k]]

    def _ensure_bm25(self) -> None:
        if self._bm25 is None or self._indexed_n != len(self._store):
            self._bm25 = BM25Index(self._store.chunks)
            self._indexed_n = len(self._store)

    def _reciprocal_rank_fusion(
        self,
        vec_hits: Sequence[Tuple[Chunk, float]],
        lex_hits: Sequence[Tuple[Chunk, float]],
    ) -> List[Tuple[Chunk, float]]:
        scores: Dict[Tuple[str, int], float] = {}
        ref: Dict[Tuple[str, int], Chunk] = {}
        for ranking in (vec_hits, lex_hits):
            for rank, (chunk, _score) in enumerate(ranking, start=1):
                key = (chunk.source, chunk.index)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
                ref[key] = chunk
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(ref[key], score) for key, score in ordered]


def _check_dims(embedder: Embedder, store: VectorStore) -> None:
    if embedder.dim != store.dim:
        raise ValueError(
            f"Embedder dim ({embedder.dim}) does not match store dim ({store.dim}). "
            "The query must be embedded with the same backend used to build the index."
        )
