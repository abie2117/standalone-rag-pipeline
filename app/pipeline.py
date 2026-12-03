from app.embeddings.service import EmbeddingService
from app.generation.answer import AnswerGenerator
from app.ingestion.chunker import chunk_text
from app.retrieval.vector_store import LocalVectorStore
from app.config import VECTOR_STORE_PATH

store=LocalVectorStore(VECTOR_STORE_PATH)
embeddings=EmbeddingService()
generator=AnswerGenerator()

def ingest_text(text:str,source:str)->int:
    chunks=chunk_text(text)
    vectors=embeddings.embed(chunks)
    store.add_documents([{'text':chunk,'source':source,'embedding':vector} for chunk,vector in zip(chunks,vectors)])
    return len(chunks)

def answer_question(question:str)->dict:
    query_vector=embeddings.embed([question])[0]
    matches=store.similarity_search(query_vector,top_k=5)
    from app.config import SIMILARITY_THRESHOLD
    matches=[m for m in matches if m['score']>=SIMILARITY_THRESHOLD]
    return generator.answer(question,matches)
