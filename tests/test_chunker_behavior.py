from app.ingestion.chunker import chunk_text

def test_chunker_preserves_content_and_overlap():
    chunks=chunk_text('one two three four five',chunk_size=3,overlap=1)
    assert chunks == ['one two three','three four five']

def test_empty_text_returns_no_chunks():
    assert chunk_text('') == []
