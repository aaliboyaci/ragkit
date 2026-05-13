import numpy as np
import pytest

from ragkit.embeddings import HashingEmbedder, build_embedder, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, WORLD! 42") == ["hello", "world", "42"]


def test_embedding_shape_and_normalization():
    emb = HashingEmbedder(dim=64)
    vectors = emb.embed(["the quick brown fox", "lazy dog"])
    assert vectors.shape == (2, 64)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_embedding_is_deterministic():
    emb = HashingEmbedder(dim=128)
    a = emb.embed(["retrieval augmented generation"])
    b = emb.embed(["retrieval augmented generation"])
    assert np.array_equal(a, b)


def test_similar_text_scores_higher_than_unrelated():
    emb = HashingEmbedder(dim=512)
    query = emb.embed(["vector search and embeddings"])[0]
    related = emb.embed(["embeddings power semantic vector search"])[0]
    unrelated = emb.embed(["the weather is sunny today"])[0]
    assert float(query @ related) > float(query @ unrelated)


def test_empty_text_yields_zero_vector():
    emb = HashingEmbedder(dim=32)
    vec = emb.embed([""])[0]
    assert np.allclose(vec, 0.0)


def test_build_embedder_factory():
    emb = build_embedder("hashing", dim=16)
    assert emb.dim == 16
    with pytest.raises(ValueError):
        build_embedder("nope")
