import pytest

from app.chunking import chunk_text


def test_empty():
    assert chunk_text("   ") == []


def test_short_text_single_chunk():
    assert chunk_text("Hello world.") == ["Hello world."]


def test_respects_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_long_sentence_is_sliced():
    chunks = chunk_text("a" * 1000, chunk_size=200, overlap=20)
    assert all(len(c) <= 200 for c in chunks)
    assert sum(len(c) for c in chunks) >= 1000


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("x", chunk_size=100, overlap=100)
