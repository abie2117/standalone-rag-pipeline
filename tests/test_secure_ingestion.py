from fastapi.testclient import TestClient

from app.ingestion.loaders import load_document_bytes
from app.main import app


def test_markdown_upload_is_decoded():
    assert load_document_bytes(b"# Policy\nRefunds take five days.", "policy.md") == "# Policy\nRefunds take five days."


def test_text_upload_accepts_utf8_bom():
    assert load_document_bytes(b"\xef\xbb\xbfHello", "notes.txt") == "Hello"


def test_unsupported_upload_extension_is_rejected():
    try:
        load_document_bytes(b"not executable", "payload.exe")
    except ValueError as exc:
        assert "Unsupported file type" in str(exc)
    else:
        raise AssertionError("Unsupported extension should be rejected")


def test_invalid_utf8_text_is_rejected():
    try:
        load_document_bytes(b"\xff\xfe", "notes.txt")
    except ValueError as exc:
        assert "UTF-8" in str(exc)
    else:
        raise AssertionError("Invalid UTF-8 should be rejected")


def test_ingest_text_endpoint_rejects_empty_text():
    client = TestClient(app)
    response = client.post("/ingest", json={"text": ""})
    assert response.status_code == 422


def test_file_ingestion_endpoint_rejects_unsupported_extension():
    client = TestClient(app)
    response = client.post(
        "/ingest/file",
        files={"file": ("payload.exe", b"not executable", "application/octet-stream")},
    )
    assert response.status_code == 422
