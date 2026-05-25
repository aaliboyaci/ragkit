"""ragkit — a tiny, hackable Retrieval-Augmented Generation engine powered by Claude.

The public surface is intentionally small:

    from ragkit import RagPipeline, Document, Chunk

Everything else (loaders, chunking, embedders, the vector store, the retriever and
the Claude client) is available under the submodules and can be composed by hand.
"""

from .chunking import Chunk, chunk_text
from .loaders import Document, load_directory, load_file
from .pipeline import Answer, Citation, RagPipeline

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "Chunk",
    "Citation",
    "Document",
    "RagPipeline",
    "chunk_text",
    "load_directory",
    "load_file",
    "__version__",
]
