import logging
from pathlib import Path
import secrets

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import API_KEY, MAX_TEXT_CHARACTERS, MAX_UPLOAD_BYTES
from app.ingestion.loaders import load_document_bytes
from app.pipeline import answer_question, ingest_text

router = APIRouter()
logger = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARACTERS)
    source: str = Field(default="manual-input", min_length=1, max_length=200)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enable shared API-key protection by setting RAG_API_KEY in the environment."""
    if API_KEY and (not x_api_key or not secrets.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required.")


@router.post("/ingest", dependencies=[Depends(require_api_key)])
def ingest(payload: IngestRequest):
    try:
        return {
            "chunks_indexed": ingest_text(payload.text, payload.source),
            "source": payload.source,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Log only the exception class; exception messages may contain credentials or connection details.
        logger.error("Document ingestion failed (exception_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Document ingestion is temporarily unavailable.") from exc


@router.post("/ingest/file", dependencies=[Depends(require_api_key)])
async def ingest_file(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="A filename is required.")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.")

    try:
        text = load_document_bytes(content, filename)
        if len(text) > MAX_TEXT_CHARACTERS:
            raise HTTPException(status_code=413, detail="Extracted document text exceeds the configured limit.")
        if not text.strip():
            raise HTTPException(status_code=422, detail="No extractable text was found in the document.")
        count = ingest_text(text, filename)
        return {"chunks_indexed": count, "source": filename}
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Log only the exception class; exception messages may contain credentials or connection details.
        logger.error("Document ingestion failed (exception_type=%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Document ingestion is temporarily unavailable.") from exc
    finally:
        await file.close()


@router.post("/ask", dependencies=[Depends(require_api_key)])
def ask(payload: AskRequest):
    try:
        return answer_question(payload.question)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Question answering is temporarily unavailable.") from exc
