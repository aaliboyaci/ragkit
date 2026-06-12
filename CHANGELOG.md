# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and this project adheres to
semantic versioning.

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
