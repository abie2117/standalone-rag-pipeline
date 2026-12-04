from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import DATABASE_URL
from app.pipeline import get_store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # The database URL is supplied by Render's private service connection.
    # Schema creation is idempotent and only runs when PostgreSQL is configured.
    if DATABASE_URL:
        get_store().ensure_schema()
    yield


app = FastAPI(
    title="Standalone RAG Pipeline",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.get("/")
def health():
    return {"status": "ok", "service": "standalone-rag-pipeline"}
