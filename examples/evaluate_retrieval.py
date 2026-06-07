"""Tiny retrieval-quality harness.

Retrieval is the part of a RAG system you can evaluate *without* calling the LLM:
given a question and the document that should answer it, does that document show up
in the top-k retrieved chunks? This script computes hit@k and mean reciprocal rank
(MRR) over a small labeled set against the sample corpus.

Run from the repo root:

    python examples/evaluate_retrieval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from the repo without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragkit import RagPipeline  # noqa: E402

# (question, substring expected in the source path of a relevant chunk)
LABELED = [
    ("What problem does RAG solve?", "rag.md"),
    ("How is cosine similarity computed?", "vector_search.md"),
    ("What is a large language model?", "ai_overview.md"),
    ("Why do we split documents into overlapping chunks?", "rag.md"),
    ("What is an embedding?", "vector_search.md"),
]

TOP_K = 4


def evaluate() -> None:
    rag = RagPipeline.from_directory("data/sample_docs")

    hits = 0
    reciprocal_ranks = []
    for question, expected_source in LABELED:
        retrieved = rag.retrieve(question, top_k=TOP_K)
        rank = _first_match_rank(retrieved, expected_source)
        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
            status = f"hit @ rank {rank}"
        else:
            reciprocal_ranks.append(0.0)
            status = "MISS"
        print(f"  {status:<14} {question}")

    n = len(LABELED)
    hit_rate = hits / n
    mrr = sum(reciprocal_ranks) / n
    print(f"\nhit@{TOP_K}: {hit_rate:.2f}   MRR: {mrr:.3f}   (n={n})")


def _first_match_rank(retrieved, expected_source: str) -> int | None:
    for rank, hit in enumerate(retrieved, start=1):
        if expected_source in hit.chunk.source:
            return rank
    return None


if __name__ == "__main__":
    evaluate()
