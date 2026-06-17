# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and this project adheres to
semantic versioning.

## [0.2.0] - 2026-06-17

Retrieval quality and answer-trust upgrades.

### Added
- `lexical.BM25Index` — BM25 keyword index over the chunks.
- `retriever.HybridRetriever` — fuses semantic + BM25 rankings with Reciprocal
  Rank Fusion. Hybrid is now the default retrieval strategy.
- `rerank.ClaudeReranker` — optional LLM re-ranking of retrieved candidates.
- `evaluation.FaithfulnessJudge` / `FaithfulnessReport` — LLM-as-judge that scores
  whether an answer's claims are supported by its cited passages.
- `ClaudeClient.complete_json` — schema-constrained structured output.
- `RagPipeline.evaluate_faithfulness`; new `Settings` knobs `use_hybrid`, `rrf_k`,
  `rerank`, `rerank_candidates`.
- `examples/evaluate_rag.py` — compares semantic vs hybrid retrieval (hit@k, MRR).

### Changed
- `RagPipeline` retrieval defaults to hybrid; `ask` supports an optional re-rank
  stage. `__repr__` now reports the active retrieval strategy.

## [0.1.0] - 2026-06-15

First public release.

### Added
- Document loaders for `.md` / `.txt` (and optional `.pdf` via `pypdf`).
- Paragraph-aware, overlapping text chunker.
- Two embedding backends: a deterministic offline hashing embedder (default) and
  an optional `sentence-transformers` semantic backend.
- File-backed `VectorStore` with brute-force cosine search and `.npz`/`.json`
  persistence.
- `Retriever` with embedder/store dimension safety checks.
- Grounded prompt construction with numbered, citable context.
- `ClaudeClient` wrapper (`complete` / `stream`) defaulting to `claude-opus-4-8`
  with adaptive thinking.
- `RagPipeline` end-to-end orchestrator with `from_directory` / `from_documents`
  / `load` / `save` and `ask` / `ask_stream`.
- `ragkit` CLI: `index`, `ask`, `retrieve`.
- Test suite covering chunking, embeddings, vector store, and the pipeline.
- GitHub Actions CI across Python 3.9 / 3.11 / 3.12.
- Sample documents, a quickstart example, and a retrieval-evaluation script.
