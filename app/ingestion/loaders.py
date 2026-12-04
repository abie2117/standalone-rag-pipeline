from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}


def load_document_bytes(content: bytes, filename: str) -> str:
    """Decode an uploaded TXT, Markdown, or PDF document without writing it to disk."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload a PDF, TXT, or Markdown file.")
    if not content:
        raise ValueError("The uploaded file is empty.")

    if suffix in {".txt", ".md", ".markdown"}:
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Text documents must use UTF-8 encoding.") from exc

    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF files are not supported.")
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("The uploaded PDF could not be read.") from exc


def load_document(path: str) -> str:
    """Local development helper. Do not expose arbitrary filesystem paths via the API."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(path)
    return load_document_bytes(file.read_bytes(), file.name)
