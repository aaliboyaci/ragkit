# Embeddings and Vector Search

An **embedding** is a fixed-length vector of numbers that represents a piece of
text (or an image, or audio) in a way that places semantically similar items close
together in space. Embeddings are what let computers measure *meaning* rather than
just matching exact words.

## Measuring similarity

The most common similarity measure for text embeddings is **cosine similarity**: the
cosine of the angle between two vectors. If the vectors are L2-normalized (scaled to
unit length), cosine similarity reduces to a simple dot product, which is fast to
compute over a whole matrix of vectors at once.

## From keyword search to semantic search

Classic keyword search matches the literal tokens in a query against the literal
tokens in documents. It misses paraphrases: a search for "car" will not match a
document that only says "automobile". Semantic search embeds both the query and the
documents, so "car" and "automobile" land near each other and both are retrieved.

## Vector stores

A vector store holds many embeddings and answers nearest-neighbor queries: "which
stored vectors are closest to this query vector?" For small collections an exact,
brute-force scan is perfectly adequate and trivially correct. For millions of
vectors, approximate nearest-neighbor (ANN) indexes such as HNSW trade a little
accuracy for a large speed-up.

## Lexical fallbacks

When a semantic embedding model is unavailable, a lightweight lexical embedder — for
example, the hashing trick applied to word counts — still captures word overlap. It
will not understand that "car" and "automobile" are synonyms, but it is deterministic,
needs no model download, and is a useful default for testing and offline use.
