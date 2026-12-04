from functools import lru_cache

from app.config import DATABASE_URL, VECTOR_STORE_PATH
from app.embeddings.service import EmbeddingService
from app.generation.answer import AnswerGenerator
from app.ingestion.chunker import chunk_text
from app.retrieval.vector_store import LocalVectorStore


@lru_cache(maxsize=1)
def get_store():
    if DATABASE_URL:
        from app.retrieval.postgres_store import PostgresVectorStore
        return PostgresVectorStore(DATABASE_URL)
    return LocalVectorStore(VECTOR_STORE_PATH)


@lru_cache(maxsize=1)
def get_embeddings() -> EmbeddingService:
    return EmbeddingService()


@lru_cache(maxsize=1)
def get_generator() -> AnswerGenerator:
    return AnswerGenerator()


def ingest_text(text: str, source: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0
    vectors = get_embeddings().embed(chunks, task_type="RETRIEVAL_DOCUMENT")
    documents = [
        {"text": chunk, "source": source, "embedding": vector}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    get_store().add_documents(documents)
    return len(chunks)


def answer_question(question: str) -> dict:
    query_vector = get_embeddings().embed(
        [question], task_type="RETRIEVAL_QUERY"
    )[0]
    matches = get_store().similarity_search(
        query_vector, top_k=10, query_text=question
    )
    from app.config import SIMILARITY_THRESHOLD

    matches = [item for item in matches if item["score"] >= SIMILARITY_THRESHOLD][:5]
    return get_generator().answer(question, matches)
