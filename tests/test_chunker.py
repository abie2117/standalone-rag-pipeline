import pytest
from app.ingestion.chunker import chunk_text

def test_chunks_nonempty_text():
    result=chunk_text("one two three four five",chunk_size=3,overlap=1)
    assert result == ["one two three", "three four five"]

def test_invalid_overlap():
    with pytest.raises(ValueError): chunk_text("hello",chunk_size=3,overlap=3)
