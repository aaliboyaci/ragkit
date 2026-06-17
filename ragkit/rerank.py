"""LLM-based re-ranking.

Vector / BM25 retrieval is fast but shallow — it scores a chunk by surface
similarity, not by whether it actually answers the question. A re-ranking stage
fixes that: over-fetch a wider candidate pool, then let Claude read each candidate
against the question and reorder them by true relevance. The cheap retriever
maximizes *recall*; the LLM re-ranker maximizes *precision* at the top.

The model is asked for structured output (a ranking of candidate ids), so parsing
is reliable, and the implementation degrades gracefully if the model omits or
duplicates ids.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .llm import ClaudeClient
from .retriever import RetrievedChunk

RERANK_SYSTEM = (
    "You are a precise relevance ranker. Given a question and a numbered list of "
    "candidate passages, rank the passages by how well each one helps answer the "
    "question. Score relevance from 0 (irrelevant) to 1 (directly answers it). "
    "Return every candidate id exactly once."
)

_RERANK_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "ranking": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "relevance": {"type": "number"},
                },
                "required": ["id", "relevance"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ranking"],
    "additionalProperties": False,
}


class ClaudeReranker:
    """Reorder retrieved candidates by LLM-judged relevance."""

    def __init__(self, llm: ClaudeClient) -> None:
        self._llm = llm

    def rerank(
        self, query: str, hits: List[RetrievedChunk], *, top_k: int
    ) -> List[RetrievedChunk]:
        """Return the ``top_k`` candidates reordered by relevance to ``query``."""
        if not hits:
            return []
        if len(hits) == 1:
            return hits[:top_k]

        prompt = self._build_prompt(query, hits)
        result = self._llm.complete_json(
            system=RERANK_SYSTEM, prompt=prompt, schema=_RERANK_SCHEMA
        )
        order = result.get("ranking", []) if isinstance(result, dict) else []
        return self._apply_ranking(hits, order)[:top_k]

    def _build_prompt(self, query: str, hits: List[RetrievedChunk]) -> str:
        blocks = []
        for i, hit in enumerate(hits, start=1):
            blocks.append(f"[{i}] {hit.chunk.text.strip()}")
        candidates = "\n\n".join(blocks)
        return (
            f"Question: {query}\n\n"
            f"Candidate passages:\n\n{candidates}\n\n"
            "Rank all candidates by relevance to the question."
        )

    @staticmethod
    def _apply_ranking(
        hits: List[RetrievedChunk], order: List[Dict[str, Any]]
    ) -> List[RetrievedChunk]:
        ranked: List[RetrievedChunk] = []
        seen: set[int] = set()
        for item in sorted(order, key=lambda x: x.get("relevance", 0.0), reverse=True):
            idx = item.get("id")
            if isinstance(idx, int) and 1 <= idx <= len(hits) and idx not in seen:
                seen.add(idx)
                ranked.append(hits[idx - 1])
        # Anything the model forgot keeps its original relative order at the end.
        for i, hit in enumerate(hits, start=1):
            if i not in seen:
                ranked.append(hit)
        return ranked
