from ragkit.chunking import Chunk
from ragkit.rerank import ClaudeReranker
from ragkit.retriever import RetrievedChunk


class FakeLLM:
    """Returns a canned ranking from complete_json."""

    def __init__(self, ranking):
        self._ranking = ranking
        self.calls = 0

    def complete_json(self, *, system, prompt, schema):
        self.calls += 1
        return {"ranking": self._ranking}


def _hits(n):
    # hits[i] has text "chunk {i}"; the reranker addresses them by 1-based id.
    return [
        RetrievedChunk(chunk=Chunk(text=f"chunk {i}", source="m", index=i), score=1.0 / (i + 1))
        for i in range(n)
    ]


def test_rerank_reorders_by_relevance():
    hits = _hits(3)
    llm = FakeLLM([{"id": 3, "relevance": 0.9}, {"id": 1, "relevance": 0.5}, {"id": 2, "relevance": 0.1}])
    out = ClaudeReranker(llm).rerank("q", hits, top_k=2)
    assert [h.chunk.text for h in out] == ["chunk 2", "chunk 0"]
    assert llm.calls == 1


def test_rerank_appends_ids_the_model_forgot():
    hits = _hits(3)
    llm = FakeLLM([{"id": 2, "relevance": 0.9}])  # only mentions one
    out = ClaudeReranker(llm).rerank("q", hits, top_k=3)
    assert out[0].chunk.text == "chunk 1"  # id 2 -> hits[1]
    assert len(out) == 3  # forgotten ones appended, none dropped


def test_rerank_ignores_out_of_range_ids():
    hits = _hits(2)
    llm = FakeLLM([{"id": 99, "relevance": 1.0}, {"id": 1, "relevance": 0.5}])
    out = ClaudeReranker(llm).rerank("q", hits, top_k=2)
    assert {h.chunk.text for h in out} == {"chunk 0", "chunk 1"}


def test_rerank_empty_hits():
    assert ClaudeReranker(FakeLLM([])).rerank("q", [], top_k=3) == []


def test_rerank_single_hit_skips_llm():
    hits = _hits(1)
    llm = FakeLLM([])
    out = ClaudeReranker(llm).rerank("q", hits, top_k=3)
    assert out == hits
    assert llm.calls == 0
