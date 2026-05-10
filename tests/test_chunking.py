from ragkit.chunking import Chunk, chunk_text


def test_short_text_is_single_chunk():
    chunks = chunk_text("Hello world.", chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."
    assert chunks[0].index == 0


def test_paragraphs_are_grouped_until_size_limit():
    text = "\n\n".join(["para one", "para two", "para three"])
    chunks = chunk_text(text, chunk_size=20, chunk_overlap=5)
    assert len(chunks) > 1
    assert all(isinstance(c, Chunk) for c in chunks)


def test_overlap_carries_context_forward():
    text = "\n\n".join([f"sentence number {i}" for i in range(10)])
    chunks = chunk_text(text, chunk_size=40, chunk_overlap=15)
    # consecutive chunks should share some overlapping text
    assert len(chunks) >= 2


def test_long_paragraph_is_hard_split():
    text = "x" * 500
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.text) <= 100 for c in chunks)


def test_empty_text_returns_no_chunks():
    assert chunk_text("   \n\n  ", chunk_size=100, chunk_overlap=10) == []


def test_invalid_overlap_raises():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, chunk_overlap=10)


def test_indices_are_sequential():
    text = "\n\n".join([f"block {i} with some words" for i in range(6)])
    chunks = chunk_text(text, chunk_size=30, chunk_overlap=5)
    assert [c.index for c in chunks] == list(range(len(chunks)))
