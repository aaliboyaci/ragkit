"""Runtime configuration for ragkit.

Settings are resolved with a simple precedence: explicit constructor argument >
environment variable > built-in default. Environment variables are read lazily so
importing ragkit never requires a configured environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_MODEL = "claude-opus-4-8"
DEFAULT_EMBEDDER = "hashing"
DEFAULT_TOP_K = 4
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_EMBED_DIM = 512
DEFAULT_MAX_TOKENS = 1024

DEFAULT_USE_HYBRID = True
DEFAULT_RRF_K = 60
DEFAULT_RERANK = False
DEFAULT_RERANK_CANDIDATES = 20


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """Central knobs for a RAG pipeline."""

    model: str = field(default_factory=lambda: os.environ.get("RAGKIT_MODEL", DEFAULT_MODEL))
    embedder: str = field(
        default_factory=lambda: os.environ.get("RAGKIT_EMBEDDER", DEFAULT_EMBEDDER)
    )
    embed_dim: int = field(default_factory=lambda: _env_int("RAGKIT_EMBED_DIM", DEFAULT_EMBED_DIM))
    top_k: int = field(default_factory=lambda: _env_int("RAGKIT_TOP_K", DEFAULT_TOP_K))
    chunk_size: int = field(
        default_factory=lambda: _env_int("RAGKIT_CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
    )
    chunk_overlap: int = field(
        default_factory=lambda: _env_int("RAGKIT_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP)
    )
    max_tokens: int = field(
        default_factory=lambda: _env_int("RAGKIT_MAX_TOKENS", DEFAULT_MAX_TOKENS)
    )

    # Retrieval strategy ----------------------------------------------------
    use_hybrid: bool = field(
        default_factory=lambda: _env_bool("RAGKIT_USE_HYBRID", DEFAULT_USE_HYBRID)
    )
    rrf_k: int = field(default_factory=lambda: _env_int("RAGKIT_RRF_K", DEFAULT_RRF_K))
    rerank: bool = field(default_factory=lambda: _env_bool("RAGKIT_RERANK", DEFAULT_RERANK))
    rerank_candidates: int = field(
        default_factory=lambda: _env_int("RAGKIT_RERANK_CANDIDATES", DEFAULT_RERANK_CANDIDATES)
    )

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if self.rerank_candidates < 1:
            raise ValueError("rerank_candidates must be >= 1")
