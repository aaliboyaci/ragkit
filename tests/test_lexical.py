from ragkit.chunking import Chunk
from ragkit.lexical import BM25Index


def _chunks(texts):
    return [Chunk(text=t, source="mem", index=i) for i, t in enumerate(texts)]


def test_bm25_ranks_keyword_match_first():
    idx = BM25Index(
        _chunks(
            [
                "the cat sat on the mat",
                "vector embeddings power cosine similarity search",
                "bananas are rich in potassium",
            ]
        )
    )
    hits = idx.search("cosine similarity embeddings", top_k=1)
    assert "embeddings" in hits[0][0].text


def test_bm25_empty_corpus_is_safe():
    idx = BM25Index([])
    assert len(idx) == 0
    assert idx.search("anything") == []


def test_bm25_scores_align_with_corpus():
    idx = BM25Index(_chunks(["alpha beta gamma", "delta epsilon"]))
    scores = idx.scores("alpha")
    assert len(scores) == 2
    assert scores[0] > scores[1]


def test_bm25_unknown_terms_score_zero():
    idx = BM25Index(_chunks(["alpha beta", "gamma delta"]))
    assert idx.scores("zzz nonexistent") == [0.0, 0.0]


def test_bm25_rare_term_outranks_common_term():
    # "potassium" appears once; "the" appears everywhere -> idf favors the rare term
    idx = BM25Index(
        _chunks(
            [
                "the report covers the the the topic",
                "the potassium content of the fruit",
            ]
        )
    )
    hits = idx.search("potassium", top_k=1)
    assert "potassium" in hits[0][0].text
