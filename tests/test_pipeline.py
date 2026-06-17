"""Pipeline tests.

These exercise indexing and retrieval end-to-end without hitting the network by
injecting a fake LLM. The hashing embedder makes retrieval deterministic.
"""

from ragkit.config import Settings
from ragkit.llm import ClaudeClient
from ragkit.loaders import Document
from ragkit.pipeline import Answer, Citation, RagPipeline


class FakeLLM(ClaudeClient):
    """A ClaudeClient stand-in that never calls the API."""

    def __init__(self, json_response=None):  # noqa: D107 - skip the real __init__
        self.model = "fake"
        self.max_tokens = 256
        self.last_prompt = None
        self.last_system = None
        self._json = json_response or {}

    def complete(self, *, system, prompt):
        self.last_system = system
        self.last_prompt = prompt
        return "ANSWER grounded in context [1]"

    def stream(self, *, system, prompt):
        self.last_system = system
        self.last_prompt = prompt
        yield "ANSWER "
        yield "grounded [1]"

    def complete_json(self, *, system, prompt, schema):
        self.last_system = system
        self.last_prompt = prompt
        return self._json


def _docs():
    return [
        Document(text="Embeddings map text to vectors for semantic search.", source="a.md"),
        Document(text="RAG retrieves passages and grounds the model's answer.", source="b.md"),
        Document(text="Bananas are a good source of potassium.", source="c.md"),
    ]


def _settings(**overrides):
    base = dict(embedder="hashing", embed_dim=256, chunk_size=200, chunk_overlap=20, top_k=2)
    base.update(overrides)
    return Settings(**base)


def test_from_documents_indexes_chunks():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    assert len(rag.store) >= 3


def test_retrieve_ranks_relevant_doc_first():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    hits = rag.retrieve("what are embeddings used for")
    assert "Embeddings" in hits[0].chunk.text


def test_semantic_mode_also_works():
    rag = RagPipeline.from_documents(_docs(), settings=_settings(use_hybrid=False))
    hits = rag.retrieve("potassium fruit")
    assert any("Bananas" in h.chunk.text for h in hits)


def test_ask_builds_grounded_prompt_and_returns_citations():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    rag._llm = FakeLLM()
    answer = rag.ask("how does RAG ground answers?")
    assert "ANSWER" in answer.text
    assert len(answer.citations) == 2
    assert answer.citations[0].index == 1
    assert "Context passages" in rag._llm.last_prompt


def test_ask_stream_yields_text():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    rag._llm = FakeLLM()
    out = "".join(rag.ask_stream("explain RAG"))
    assert "ANSWER" in out


def test_ask_with_rerank_returns_top_k():
    rag = RagPipeline.from_documents(_docs(), settings=_settings(rerank=True, rerank_candidates=3))
    rag._llm = FakeLLM(json_response={"ranking": [{"id": 1, "relevance": 0.9}, {"id": 2, "relevance": 0.4}]})
    answer = rag.ask("how does RAG ground answers?")
    assert "ANSWER" in answer.text
    assert len(answer.citations) == 2  # reranked down to top_k


def test_evaluate_faithfulness():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    rag._llm = FakeLLM(
        json_response={
            "claims": [
                {"claim": "RAG grounds answers", "supported": True, "support_passage": 1, "reason": "ok"},
                {"claim": "made up", "supported": False, "support_passage": None, "reason": "no support"},
            ]
        }
    )
    answer = Answer(text="...", citations=[Citation(index=1, source="b.md", score=0.5, text="RAG grounds answers.")])
    report = rag.evaluate_faithfulness("what is rag?", answer)
    assert report.total == 2
    assert report.score == 0.5


def test_len_and_repr():
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    assert len(rag) == len(rag.store)
    assert "RagPipeline(chunks=" in repr(rag)
    assert "hybrid" in repr(rag)
    assert "hashing" in repr(rag)


def test_save_and_reload_preserves_index(tmp_path):
    rag = RagPipeline.from_documents(_docs(), settings=_settings())
    path = tmp_path / "store"
    rag.save(path)

    reloaded = RagPipeline.load(path, settings=_settings())
    assert len(reloaded.store) == len(rag.store)
    hits = reloaded.retrieve("potassium fruit")
    assert any("Bananas" in h.chunk.text for h in hits)
