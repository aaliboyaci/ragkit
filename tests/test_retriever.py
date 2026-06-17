import pytest

from ragkit.chunking import Chunk
from ragkit.embeddings import HashingEmbedder
from ragkit.retriever import HybridRetriever, Retriever
from ragkit.vectorstore import VectorStore


def _store(texts, dim=256):
    emb = HashingEmbedder(dim=dim)
    store = VectorStore(dim=dim)
    chunks = [Chunk(text=t, source="mem", index=i) for i, t in enumerate(texts)]
    store.add(emb.embed(texts), chunks)
    return store, emb


CORPUS = [
    "cats and dogs are common household pets",
    "vector databases store embeddings for semantic search",
    "the stock market rose sharply today",
]


def test_semantic_retriever_returns_results():
    store, emb = _store(CORPUS)
    r = Retriever(store, emb, top_k=2)
    hits = r.retrieve("store embeddings for semantic search")
    assert len(hits) == 2
    assert "embeddings" in hits[0].chunk.text


def test_hybrid_ranks_relevant_chunk_first():
    store, emb = _store(CORPUS)
    r = HybridRetriever(store, emb, top_k=2)
    hits = r.retrieve("where are embeddings stored for search")
    assert "embeddings" in hits[0].chunk.text


def test_hybrid_empty_store_returns_empty():
    store = VectorStore(dim=16)
    emb = HashingEmbedder(dim=16)
    assert HybridRetriever(store, emb).retrieve("query") == []


def test_hybrid_rebuilds_bm25_after_indexing():
    # Retriever created before any documents exist; it must pick them up lazily.
    store = VectorStore(dim=128)
    emb = HashingEmbedder(dim=128)
    r = HybridRetriever(store, emb, top_k=1)

    texts = ["alpha is the first topic", "beta is the second topic"]
    chunks = [Chunk(text=t, source="mem", index=i) for i, t in enumerate(texts)]
    store.add(emb.embed(texts), chunks)

    hits = r.retrieve("alpha")
    assert hits and "alpha" in hits[0].chunk.text


def test_empty_query_raises():
    store, emb = _store(CORPUS)
    with pytest.raises(ValueError):
        HybridRetriever(store, emb).retrieve("   ")


def test_dim_mismatch_raises():
    store = VectorStore(dim=8)
    emb = HashingEmbedder(dim=16)
    with pytest.raises(ValueError):
        HybridRetriever(store, emb)
