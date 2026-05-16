import numpy as np
import pytest

from ragkit.chunking import Chunk
from ragkit.embeddings import HashingEmbedder
from ragkit.vectorstore import VectorStore


def _make_chunks(texts):
    return [Chunk(text=t, source="mem", index=i) for i, t in enumerate(texts)]


def test_add_and_len():
    emb = HashingEmbedder(dim=32)
    texts = ["alpha beta", "gamma delta"]
    store = VectorStore(dim=32)
    store.add(emb.embed(texts), _make_chunks(texts))
    assert len(store) == 2


def test_search_returns_most_similar_first():
    emb = HashingEmbedder(dim=256)
    texts = [
        "cats and dogs are common pets",
        "vector databases store embeddings",
        "the stock market rose today",
    ]
    store = VectorStore(dim=256)
    store.add(emb.embed(texts), _make_chunks(texts))

    query = emb.embed(["how do embeddings get stored"])[0]
    results = store.search(query, top_k=2)
    assert len(results) == 2
    assert results[0][0].text == "vector databases store embeddings"
    # scores should be sorted descending
    assert results[0][1] >= results[1][1]


def test_dim_mismatch_raises():
    store = VectorStore(dim=8)
    with pytest.raises(ValueError):
        store.add(np.zeros((1, 4), dtype=np.float32), _make_chunks(["x"]))


def test_search_on_empty_store_returns_empty():
    store = VectorStore(dim=8)
    assert store.search(np.zeros(8, dtype=np.float32)) == []


def test_save_and_load_roundtrip(tmp_path):
    emb = HashingEmbedder(dim=64)
    texts = ["first chunk text", "second chunk text", "third chunk text"]
    store = VectorStore(dim=64)
    store.add(emb.embed(texts), _make_chunks(texts))

    path = tmp_path / "store"
    store.save(path)
    loaded = VectorStore.load(path)

    assert len(loaded) == len(store)
    assert loaded.dim == store.dim
    assert [c.text for c in loaded.chunks] == texts

    query = emb.embed(["second"])[0]
    assert loaded.search(query, top_k=1)[0][0].text == store.search(query, top_k=1)[0][0].text
