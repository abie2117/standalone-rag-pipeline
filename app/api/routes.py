from fastapi import APIRouter,HTTPException
from pydantic import BaseModel,Field
from app.pipeline import answer_question,ingest_text
from app.ingestion.loaders import load_document
router=APIRouter()
class IngestRequest(BaseModel):
    text:str|None=None
    path:str|None=None
    source:str='manual-input'
class AskRequest(BaseModel):
    question:str=Field(min_length=2)
@router.post('/ingest')
def ingest(payload:IngestRequest):
    try:
        if bool(payload.text)==bool(payload.path): raise ValueError('Provide exactly one of text or path')
        content=load_document(payload.path) if payload.path else payload.text
        return {'chunks_indexed':ingest_text(content,payload.source if not payload.path else payload.path)}
    except Exception as exc: raise HTTPException(status_code=400,detail=str(exc))
@router.post('/ask')
def ask(payload:AskRequest):
    try: return answer_question(payload.question)
    except Exception as exc: raise HTTPException(status_code=500,detail=str(exc))
