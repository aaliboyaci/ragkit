# Architecture

`ragkit` is split into single-responsibility modules. Data flows left to right;
each arrow is a plain Python call with simple, testable inputs and outputs.

```
loaders → chunking → embeddings → vectorstore → retriever → prompts → llm
                                                    ▲
                                              pipeline (orchestrates all of the above)
```

## Modules

| Module            | Responsibility                                                        |
| ----------------- | -------------------------------------------------------------------- |
| `config`          | Resolve settings from args / env / defaults (`Settings`).            |
| `loaders`         | Read files into `Document` objects (`.md`, `.txt`, optional `.pdf`). |
| `chunking`        | Split documents into overlapping `Chunk`s (paragraph-aware).         |
| `embeddings`      | Map text → L2-normalized vectors. Hashing (default) or semantic.     |
| `vectorstore`     | Store vectors + chunks; brute-force cosine search; save/load.        |
| `retriever`       | Embed a query and fetch the nearest chunks.                          |
| `prompts`         | Build the system prompt and the numbered, citable context block.     |
| `llm`             | Thin Claude (`anthropic`) wrapper: `complete` / `stream`.            |
| `pipeline`        | `RagPipeline` — ties everything together; the main entry point.      |
| `cli`             | `ragkit index` / `ask` / `retrieve`.                                 |

## Design choices

**Brute-force search.** For the hundreds-to-thousands of chunks this library
targets, an exact cosine scan over a NumPy matrix is fast, obviously correct, and
needs no external vector database. Approximate indexes (HNSW, IVF) only pay off at
millions of vectors.

**Offline-by-default embeddings.** The hashing embedder is deterministic and needs
no model download, so tests and CI run with zero network access and the indexing
path needs no API key. Real semantic embeddings are one config flag away.

**Same embedder on both sides.** The query must be embedded with the same backend
that built the index. The `Retriever` enforces this by checking embedding
dimensions and raising early if they disagree.

**Grounding is explicit.** The system prompt instructs Claude to answer only from
the numbered passages and to cite them, and `prompts.build_prompt` numbers each
chunk so citations like `[1]` map back to a concrete source.

**Lazy LLM construction.** `RagPipeline` only constructs the Claude client when you
actually call `ask` / `ask_stream`, so building and saving an index never requires
an API key.

## Extending it

- **New embedder:** implement the `Embedder` protocol (`dim` + `embed`) and register
  it in `embeddings.build_embedder`.
- **New loader:** add a branch in `loaders.load_file` for the file type.
- **Re-ranking:** post-process the list returned by `Retriever.retrieve` before it
  reaches `prompts.build_prompt`.
- **Hybrid search:** combine lexical and semantic scores inside a custom retriever.
