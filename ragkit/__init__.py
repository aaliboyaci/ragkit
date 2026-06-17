"""ragkit — a tiny, hackable Retrieval-Augmented Generation engine powered by Claude.

The public surface is intentionally small:

    from ragkit import RagPipeline, Document, Chunk

Retrieval quality (hybrid + re-ranking) and trust (faithfulness evaluation) are
exposed too:

    from ragkit import HybridRetriever, BM25Index, ClaudeReranker, FaithfulnessJudge

Everything else (loaders, chunking, embedders, the vector store and the Claude
client) is available under the submodules and can be composed by hand.
"""

from .chunking import Chunk, chunk_text
from .evaluation import ClaimVerdict, FaithfulnessJudge, FaithfulnessReport
from .lexical import BM25Index
from .loaders import Document, load_directory, load_file
from .pipeline import Answer, Citation, RagPipeline
from .rerank import ClaudeReranker
from .retriever import HybridRetriever, RetrievedChunk, Retriever

__version__ = "0.2.0"

__all__ = [
    "Answer",
    "BM25Index",
    "Chunk",
    "Citation",
    "ClaimVerdict",
    "ClaudeReranker",
    "Document",
    "FaithfulnessJudge",
    "FaithfulnessReport",
    "HybridRetriever",
    "RagPipeline",
    "RetrievedChunk",
    "Retriever",
    "chunk_text",
    "load_directory",
    "load_file",
    "__version__",
]
