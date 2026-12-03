from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(title="Standalone RAG Pipeline", version="0.1.0")
app.include_router(router)

@app.get("/")
def health():
    return {"status": "ok", "service": "standalone-rag-pipeline"}
