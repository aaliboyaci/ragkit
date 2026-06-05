"""Minimal end-to-end example.

Run from the repo root:

    python examples/quickstart.py "What problem does RAG solve?"

Indexing uses the offline hashing embedder, so it works without any API key. The
final answer-generation step calls Claude and needs ANTHROPIC_API_KEY set.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from the repo without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragkit import RagPipeline  # noqa: E402


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "What problem does RAG solve?"

    print(f"Indexing data/sample_docs ...")
    rag = RagPipeline.from_directory("data/sample_docs")
    print(f"  indexed {len(rag.store)} chunks\n")

    # Show retrieval on its own first (no API key needed).
    print(f"Question: {question}\n")
    print("Top retrieved chunks:")
    for hit in rag.retrieve(question):
        preview = hit.chunk.text.strip().replace("\n", " ")[:90]
        print(f"  score={hit.score:.3f}  {preview}...")

    # Then the grounded answer (needs ANTHROPIC_API_KEY).
    print("\nGrounded answer from Claude:\n")
    try:
        answer = rag.ask(question)
    except Exception as exc:  # noqa: BLE001 - friendly message for the demo
        print(f"  (skipped LLM step: {exc})")
        return

    print(answer.text)
    print("\nSources:")
    for cite in answer.citations:
        print(f"  [{cite.index}] {cite.source} (score={cite.score:.3f})")


if __name__ == "__main__":
    main()
