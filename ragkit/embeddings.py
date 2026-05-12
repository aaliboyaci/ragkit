"""Embedding backends.

An embedder maps text to a dense, L2-normalized vector so that cosine similarity
(a plain dot product, once normalized) measures semantic closeness.

Two backends ship with ragkit:

``HashingEmbedder`` (default)
    A deterministic bag-of-words embedder using the hashing trick. It needs no
    model download and no network, which makes it perfect for tests, CI and
    quick local experiments. It captures lexical overlap, not deep semantics.

``SentenceTransformerEmbedder`` (optional)
    Wraps ``sentence-transformers`` for real semantic embeddings. Install with
    ``pip install ragkit[semantic]``.

Both implement the :class:`Embedder` protocol, so the rest of the pipeline does
not care which one it is given.
"""

from __future__ import annotations

import hashlib
import re
from typing import List, Protocol, Sequence, runtime_checkable

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn text into vectors."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def tokenize(text: str) -> List[str]:
    """Lowercase word/number tokenizer shared by the lexical backend."""
    return _TOKEN.findall(text.lower())


class HashingEmbedder:
    """Deterministic, dependency-free embedder using the hashing trick.

    Each token is hashed into one of ``dim`` buckets; a signed hash bit decides
    whether it adds or subtracts, which reduces collision bias. The resulting
    term-frequency vector is L2-normalized.
    """

    name = "hashing"

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                bucket, sign = self._hash(token)
                vectors[row, bucket] += sign
        return _l2_normalize(vectors)

    def _hash(self, token: str) -> tuple[int, int]:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], "little")
        bucket = value % self._dim
        sign = 1 if (value >> 63) & 1 else -1
        return bucket, sign


class SentenceTransformerEmbedder:
    """Semantic embedder backed by ``sentence-transformers`` (optional)."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - only without the extra
            raise ImportError(
                "SentenceTransformerEmbedder requires the optional 'sentence-transformers' "
                "dependency. Install it with: pip install ragkit[semantic]"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(list(texts), convert_to_numpy=True)
        return _l2_normalize(vectors.astype(np.float32))


def build_embedder(name: str, *, dim: int = 512) -> Embedder:
    """Factory: resolve an embedder by name."""
    key = name.lower()
    if key in {"hashing", "hash", "lexical"}:
        return HashingEmbedder(dim=dim)
    if key in {"sentence-transformers", "semantic", "st"}:
        return SentenceTransformerEmbedder()
    raise ValueError(f"Unknown embedder {name!r}. Use 'hashing' or 'sentence-transformers'.")


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
