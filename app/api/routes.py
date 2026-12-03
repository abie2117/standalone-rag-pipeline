from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.pipeline import answer_question, ingest_text

router = APIRouter()

class IngestRequest(BaseModel):
    text: str = Field(min_length=1)
    source: str = "manual-input"

class AskRequest(BaseModel):
    question: str = Field(min_length=2)

@router.post("/ingest")
def ingest(payload: IngestRequest):
    try:
        return {"chunks_indexed": ingest_text(payload.text, payload.source)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@router.post("/ask")
def ask(payload: AskRequest):
    try:
        return answer_question(payload.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
