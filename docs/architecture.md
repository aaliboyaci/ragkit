# Architecture

`ragkit` is split into single-responsibility modules. Data flows left to right;
each arrow is a plain Python call with simple, testable inputs and outputs.

```
loaders → chunking → embeddings → vectorstore ─┐
                                                ├─ retriever ─ (rerank) ─ prompts ─ llm
                          lexical (BM25) ───────┘                                    │
                                                                          evaluation (judge)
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
| `lexical`         | BM25 keyword index over the chunks.                                  |
| `retriever`       | `Retriever` (semantic) and `HybridRetriever` (semantic + BM25 RRF).  |
| `rerank`          | `ClaudeReranker` — LLM re-ordering of candidates by relevance.       |
| `prompts`         | Build the system prompt and the numbered, citable context block.     |
| `llm`             | Thin Claude wrapper: `complete` / `stream` / `complete_json`.        |
| `evaluation`      | `FaithfulnessJudge` — LLM-as-judge faithfulness scoring.             |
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

## Retrieval strategy

`Settings.use_hybrid` (default `True`) selects `HybridRetriever`, which fuses two
rankings with **Reciprocal Rank Fusion**: each candidate scores
`Σ 1/(rrf_k + rank)` across the semantic and BM25 rankings. RRF only looks at rank
position, so the two incomparable score scales (cosine vs BM25) never need
normalizing. Set `use_hybrid=False` for pure semantic search.

When `Settings.rerank` is on, the pipeline over-fetches `rerank_candidates` chunks
and passes them to `ClaudeReranker`, which asks Claude for a structured relevance
ranking and reorders down to `top_k`. Cheap retrieval maximizes recall; the LLM
maximizes precision at the top.

The BM25 index is rebuilt lazily from the store's chunks whenever the corpus size
changes, so it needs no separate persistence — `save`/`load` only handle vectors.

## Trust: faithfulness evaluation

`FaithfulnessJudge` (LLM-as-judge) decomposes an answer into atomic claims and
checks each against the cited passages, returning a `FaithfulnessReport` whose
`score` is `supported_claims / total_claims`. It uses `complete_json` with a JSON
schema (`output_config.format`), so verdicts parse reliably.

## Extending it

- **New embedder:** implement the `Embedder` protocol (`dim` + `embed`) and register
  it in `embeddings.build_embedder`.
- **New loader:** add a branch in `loaders.load_file` for the file type.
- **Query rewriting:** rewrite/expand the query before `retrieve` (a natural next
  stage in `_retrieve_for_answer`).
- **Custom fusion:** adjust `rrf_k` or weight the rankings inside
  `HybridRetriever._reciprocal_rank_fusion`.
