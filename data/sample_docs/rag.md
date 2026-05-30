# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation is a pattern that combines an information retrieval
system with a generative language model. Rather than answering purely from its
trained weights, the model is given relevant passages fetched from a knowledge base
and is asked to answer using them.

## The problem RAG solves

Language models have two structural weaknesses: their knowledge is frozen at
training time, and they can hallucinate confident but wrong answers. RAG addresses
both. By supplying fresh, source-of-truth passages at query time, RAG keeps answers
current and lets them be checked against citations.

## How a RAG pipeline works

A typical pipeline has two phases.

**Indexing (offline):**

1. Load documents from their sources.
2. Split each document into smaller, overlapping chunks.
3. Embed each chunk into a vector that captures its meaning.
4. Store the vectors in a vector store for fast similarity search.

**Querying (online):**

1. Embed the user's question with the same embedder.
2. Retrieve the chunks whose vectors are most similar to the question.
3. Build a prompt that places the retrieved chunks in front of the question.
4. Ask the language model to answer using only those chunks, with citations.

## Why chunking and overlap matter

Documents are split because embeddings represent a bounded amount of text well; a
whole document averaged into one vector loses detail. Overlap between adjacent
chunks ensures that a relevant sentence near a boundary is not cut in half and lost
from every chunk.

## Grounding and citations

The defining discipline of RAG is *grounding*: instructing the model to answer from
the retrieved context rather than its memory, and to cite which passage supports each
claim. Citations make answers auditable — a reader can follow each claim back to its
source.
