# ragkit — a tiny, hackable RAG engine powered by Claude

[![CI](https://github.com/aaliboyaci/ragkit/actions/workflows/ci.yml/badge.svg)](https://github.com/aaliboyaci/ragkit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

`ragkit` is a small Retrieval-Augmented Generation (RAG) library you can read in
an afternoon. It ingests your documents, splits them into chunks, embeds them,
stores the vectors, retrieves the most relevant passages for a question, and asks
[Claude](https://www.anthropic.com/) to answer **using only those passages** —
with inline citations back to the source chunks.

It is deliberately dependency-light:

- **No vector database required.** Vectors live in a NumPy array and persist to a
  single `.npz` + `.json` pair on disk.
- **No embedding API key required.** The default embedder is a deterministic
  hashing embedder that runs anywhere — so the tests and the CI pipeline work
  offline. Swap in `sentence-transformers` with one config flag when you want
  semantic embeddings.
- **One LLM dependency.** Generation goes through the official
  `anthropic` SDK and defaults to `claude-opus-4-8` with adaptive thinking.

```
┌──────────┐   ┌──────────┐   ┌───────────┐   ┌──────────────┐   ┌─────────┐
│  loaders │──▶│ chunking │──▶│ embeddings│──▶│ vector store │──▶│retriever│──┐
└──────────┘   └──────────┘   └───────────┘   └──────────────┘   └─────────┘  │
                                                                               ▼
                                                            ┌─────────────────────┐
                                                            │  Claude (generation) │
                                                            └─────────────────────┘
```

## Install

```bash
git clone https://github.com/aaliboyaci/ragkit.git
cd ragkit
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Set your Anthropic API key (only needed for the answer-generation step):

```bash
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

## Quickstart (CLI)

```bash
# 1. Build an index from a folder of .md / .txt files
ragkit index data/sample_docs --store .ragstore

# 2. Ask a question
ragkit ask "What problem does RAG solve?" --store .ragstore
```

`ragkit ask` retrieves the top-k chunks, prints which sources it used, and streams
Claude's grounded answer.

## Quickstart (Python)

```python
from ragkit import RagPipeline

rag = RagPipeline.from_directory("data/sample_docs")
answer = rag.ask("How do embeddings enable semantic search?")
print(answer.text)
for cite in answer.citations:
    print(f"  [{cite.index}] {cite.source} (score={cite.score:.3f})")
```

## Why this exists

I built `ragkit` to have a clean, end-to-end reference implementation of the RAG
pattern — the kind of thing that's usually buried inside a framework. Every stage
is a small, separately testable module so you can see exactly what each step does
and replace any of them.

See [`docs/architecture.md`](docs/architecture.md) for the design walkthrough.

## Roadmap

Ideas I'd like to explore next, roughly in order:

- [ ] Hybrid retrieval (combine lexical + semantic scores).
- [ ] A cross-encoder re-ranking stage between retrieval and generation.
- [ ] Streaming citations as they're resolved, not just at the end.
- [ ] An optional on-disk approximate index (HNSW) for larger corpora.
- [ ] Answer-faithfulness evaluation (does the answer stay within its citations?).

Contributions and ideas welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
