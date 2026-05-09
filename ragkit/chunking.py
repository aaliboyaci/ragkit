"""Text chunking.

Long documents are split into overlapping windows so that (a) each chunk fits
comfortably in an embedding and (b) a relevant sentence that straddles a window
boundary still lands wholly inside at least one chunk.

The splitter is paragraph-aware: it accumulates whole paragraphs until adding the
next one would exceed ``chunk_size``, then emits a chunk and carries an ``overlap``
tail of characters into the next window. Paragraphs longer than ``chunk_size`` on
their own are hard-split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    """A slice of a document, ready to be embedded."""

    text: str
    source: str
    index: int
    metadata: Dict[str, str] = field(default_factory=dict)


def chunk_text(
    text: str,
    *,
    source: str = "memory",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Chunk]:
    """Split ``text`` into overlapping :class:`Chunk` objects."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")

    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]
    if not paragraphs:
        return []

    windows: List[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                windows.append(current)
                current = ""
            windows.extend(_hard_split(para, chunk_size, chunk_overlap))
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            windows.append(current)
            current = _carry_overlap(current, chunk_overlap, para)

    if current:
        windows.append(current)

    return [
        Chunk(text=w, source=source, index=i, metadata={"chars": str(len(w))})
        for i, w in enumerate(windows)
    ]


def _carry_overlap(previous: str, overlap: int, next_para: str) -> str:
    tail = previous[-overlap:] if overlap else ""
    joined = f"{tail}\n\n{next_para}".strip()
    return joined


def _hard_split(text: str, chunk_size: int, overlap: int) -> List[str]:
    step = chunk_size - overlap
    return [text[i : i + chunk_size] for i in range(0, len(text), step)]
