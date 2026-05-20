"""Prompt construction for grounded generation.

The whole point of RAG is to make the model answer *from the retrieved context*
rather than from its parametric memory. That discipline lives here: a system
prompt that sets the rules, and a context builder that numbers each chunk so the
model can cite it as ``[1]``, ``[2]`` and so on.
"""

from __future__ import annotations

from typing import List

from .retriever import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a careful research assistant. Answer the user's question using ONLY "
    "the numbered context passages provided. Cite the passages you rely on inline "
    "using their bracketed numbers, e.g. [1] or [2][3]. "
    "If the context does not contain enough information to answer, say so plainly "
    "instead of guessing. Be concise and do not invent sources."
)


def build_context_block(hits: List[RetrievedChunk]) -> str:
    """Render retrieved chunks as a numbered, citable context block."""
    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(f"[{i}] (source: {hit.chunk.source})\n{hit.chunk.text.strip()}")
    return "\n\n".join(parts)


def build_prompt(question: str, hits: List[RetrievedChunk]) -> str:
    """Assemble the user-turn prompt from the question and retrieved context."""
    if not hits:
        return (
            f"Question: {question}\n\n"
            "No context passages were retrieved. Tell the user you do not have "
            "enough information to answer."
        )
    context = build_context_block(hits)
    return (
        f"Context passages:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the passages above, and cite them by number."
    )
