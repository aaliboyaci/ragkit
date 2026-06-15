"""Pipeline tests.

These exercise indexing and retrieval end-to-end without hitting the network by
injecting a fake LLM. The hashing embedder makes retrieval deterministic.
"""

from ragkit.config import Settings
from ragkit.llm import ClaudeClient
from ragkit.loaders import Document
from ragkit.pipeline import RagPipeline


class FakeLLM(ClaudeClient):
    """A ClaudeClient stand-in that echoes the prompt instead of calling the API."""

    def __init__(self):  # noqa: D107 - deliberately skip the real __init__
        self.model = "fake"
        self.max_tokens = 256
        self.last_prompt = None
        self.last_system = None

    def complete(self, *, system, prompt):
        self.last_system = system
        self.last_prompt = prompt
        return "ANSWER grounded in context [1]"

    def stream(self, *, system, prompt):
        self.last_system = system
        self.last_prompt = prompt
        yield "ANSWER "
        yield "grounded [1]"


def _docs():
    return [
        Document(text="Embeddings map text to vectors for semantic search.", source="a.md"),
        Document(text="RAG retrieves passages and grounds the model's answer.", source="b.md"),
        Document(text="Bananas are a good source of potassium.", source="c.md"),
    ]


def _settings():
    return Settings(embedder="hashing", embed_dim=256, chunk_size=200, chunk_overlap=20, top_k=2)


def test_from_documents_indexes_chunks():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    assert len(rag.store) >= 3


def test_retrieve_ranks_relevant_doc_first():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    hits = rag.retrieve("what are embeddings used for")
    assert "Embeddings" in hits[0].chunk.text


def test_ask_builds_grounded_prompt_and_returns_citations():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    rag._llm = FakeLLM()
    answer = rag.ask("how does RAG ground answers?")
    assert "ANSWER" in answer.text
    assert len(answer.citations) == 2
    assert answer.citations[0].index == 1
    # the retrieved context must have been placed into the prompt
    assert "Context passages" in rag._llm.last_prompt


def test_ask_stream_yields_text():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    rag._llm = FakeLLM()
    out = "".join(rag.ask_stream("explain RAG"))
    assert "ANSWER" in out


def test_len_and_repr():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    assert len(rag) == len(rag.store)
    assert "RagPipeline(chunks=" in repr(rag)
    assert "hashing" in repr(rag)


def test_save_and_reload_preserves_index(tmp_path):
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    path = tmp_path / "store"
    rag.save(path)

    reloaded = RagPipeline.load(path, settings=_settings())
    assert len(reloaded.store) == len(rag.store)
    hits = reloaded.retrieve("potassium fruit")
    assert any("Bananas" in h.chunk.text for h in hits)
