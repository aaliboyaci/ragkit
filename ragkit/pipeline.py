"""The end-to-end RAG pipeline.

``RagPipeline`` ties the stages together:

    documents → chunks → embeddings → vector store → retrieval → (re-rank) → Claude

It is the one class most users touch. Build it from a directory, an existing
index, or by hand, then call :meth:`ask`. Retrieval defaults to hybrid
(semantic + BM25); optional LLM re-ranking and faithfulness evaluation are
available through settings / methods.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

from .chunking import Chunk, chunk_text
from .config import Settings
from .embeddings import Embedder, build_embedder
from .evaluation import FaithfulnessJudge, FaithfulnessReport
from .llm import ClaudeClient
from .loaders import Document, load_directory
from .prompts import SYSTEM_PROMPT, build_prompt
from .rerank import ClaudeReranker
from .retriever import HybridRetriever, RetrievedChunk, Retriever
from .vectorstore import VectorStore


@dataclass
class Citation:
    """A source the answer drew on."""

    index: int
    source: str
    score: float
    text: str


@dataclass
class Answer:
    """A generated answer plus the citations behind it."""

    text: str
    citations: List[Citation] = field(default_factory=list)


class RagPipeline:
    """Index documents and answer questions over them with Claude."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        settings: Optional[Settings] = None,
        llm: Optional[ClaudeClient] = None,
    ) -> None:
        self.settings = settings or Settings()
        self.store = store
        self.embedder = embedder
        self.retriever = self._build_retriever()
        self._llm = llm
        self._reranker: Optional[ClaudeReranker] = None

    def __len__(self) -> int:
        """Number of indexed chunks."""
        return len(self.store)

    def __repr__(self) -> str:
        strategy = "hybrid" if self.settings.use_hybrid else "semantic"
        return (
            f"RagPipeline(chunks={len(self.store)}, retrieval={strategy!r}, "
            f"rerank={self.settings.rerank}, embedder={self.settings.embedder!r}, "
            f"model={self.settings.model!r}, top_k={self.settings.top_k})"
        )

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_documents(
        cls, documents: Sequence[Document], *, settings: Optional[Settings] = None
    ) -> "RagPipeline":
        """Build a fresh pipeline by indexing a batch of documents in memory."""
        settings = settings or Settings()
        embedder = build_embedder(settings.embedder, dim=settings.embed_dim)
        store = VectorStore(dim=embedder.dim)
        pipeline = cls(store, embedder, settings=settings)
        pipeline.add_documents(documents)
        return pipeline

    @classmethod
    def from_directory(
        cls, path: str | os.PathLike, *, settings: Optional[Settings] = None
    ) -> "RagPipeline":
        """Build a pipeline by loading and indexing every document under ``path``."""
        return cls.from_documents(load_directory(path), settings=settings)

    @classmethod
    def load(
        cls, store_path: str | os.PathLike, *, settings: Optional[Settings] = None
    ) -> "RagPipeline":
        """Load a previously-saved index from disk."""
        settings = settings or Settings()
        store = VectorStore.load(store_path)
        embedder = build_embedder(settings.embedder, dim=store.dim)
        return cls(store, embedder, settings=settings)

    # ------------------------------------------------------------------ indexing
    def add_documents(self, documents: Sequence[Document]) -> int:
        """Chunk, embed and store a batch of documents. Returns chunk count."""
        chunks = self._chunk_documents(documents)
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.add(vectors, chunks)
        return len(chunks)

    def save(self, store_path: str | os.PathLike) -> None:
        """Persist the underlying vector store to disk."""
        self.store.save(Path(store_path))

    # ------------------------------------------------------------------ querying
    def retrieve(self, question: str, *, top_k: int | None = None) -> List[RetrievedChunk]:
        """Expose the retrieval step on its own (useful for debugging/eval)."""
        return self.retriever.retrieve(question, top_k=top_k)

    def ask(self, question: str, *, top_k: int | None = None) -> Answer:
        """Retrieve context and return a grounded answer from Claude."""
        hits = self._retrieve_for_answer(question, top_k=top_k)
        prompt = build_prompt(question, hits)
        text = self.llm.complete(system=SYSTEM_PROMPT, prompt=prompt)
        return Answer(text=text, citations=_citations(hits))

    def ask_stream(self, question: str, *, top_k: int | None = None) -> Iterator[str]:
        """Stream a grounded answer token-by-token."""
        hits = self._retrieve_for_answer(question, top_k=top_k)
        prompt = build_prompt(question, hits)
        yield from self.llm.stream(system=SYSTEM_PROMPT, prompt=prompt)

    def evaluate_faithfulness(self, question: str, answer: Answer) -> FaithfulnessReport:
        """Judge whether ``answer``'s claims are supported by its cited passages."""
        return FaithfulnessJudge(self.llm).judge(question, answer.text, answer.citations)

    # ------------------------------------------------------------------ internals
    @property
    def llm(self) -> ClaudeClient:
        """Lazily construct the Claude client (so indexing needs no API key)."""
        if self._llm is None:
            self._llm = ClaudeClient(
                model=self.settings.model, max_tokens=self.settings.max_tokens
            )
        return self._llm

    @property
    def reranker(self) -> ClaudeReranker:
        """Lazily construct the LLM re-ranker."""
        if self._reranker is None:
            self._reranker = ClaudeReranker(self.llm)
        return self._reranker

    def _build_retriever(self):
        if self.settings.use_hybrid:
            return HybridRetriever(
                self.store,
                self.embedder,
                top_k=self.settings.top_k,
                rrf_k=self.settings.rrf_k,
            )
        return Retriever(self.store, self.embedder, top_k=self.settings.top_k)

    def _retrieve_for_answer(
        self, question: str, *, top_k: int | None
    ) -> List[RetrievedChunk]:
        k = top_k if top_k is not None else self.settings.top_k
        if not self.settings.rerank:
            return self.retrieve(question, top_k=k)
        # Over-fetch a wider pool, then let the LLM re-rank down to k.
        candidates = self.retrieve(question, top_k=self.settings.rerank_candidates)
        return self.reranker.rerank(question, candidates, top_k=k)

    def _chunk_documents(self, documents: Sequence[Document]) -> List[Chunk]:
        chunks: List[Chunk] = []
        for doc in documents:
            doc_chunks = chunk_text(
                doc.text,
                source=doc.source,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            chunks.extend(doc_chunks)
        # Re-index chunks globally so citation numbers are stable across documents.
        for i, chunk in enumerate(chunks):
            chunk.index = i
        return chunks


def _citations(hits: Sequence[RetrievedChunk]) -> List[Citation]:
    return [
        Citation(
            index=i,
            source=hit.chunk.source,
            score=hit.score,
            text=hit.chunk.text,
        )
        for i, hit in enumerate(hits, start=1)
    ]
