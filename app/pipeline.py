import os
from openai import OpenAI
from app.ingestion.chunker import chunk_text
from app.retrieval.store import LocalVectorStore

client = OpenAI()
store = LocalVectorStore(os.getenv("VECTOR_STORE_PATH", "./data/vectors.json"))
EMBED_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

def embed(texts):
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]

def ingest_text(text, source):
    chunks = chunk_text(text)
    vectors = embed(chunks)
    store.add([{"text": t, "source": source, "embedding": v} for t, v in zip(chunks, vectors)])
    return len(chunks)

def answer_question(question):
    matches = store.search(embed([question])[0], top_k=5)
    threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))
    matches = [m for m in matches if m["score"] >= threshold]
    if not matches:
        return {"answer": "I don't have enough information in the indexed documents to answer that.", "citations": [], "abstained": True}
    context = "\n\n".join(f"[{i+1}] Source: {m['source']}\n{m['text']}" for i,m in enumerate(matches))
    response = client.chat.completions.create(model=CHAT_MODEL, temperature=0, messages=[
        {"role":"system","content":"Answer only from the supplied context. If it does not support an answer, say so. Cite supporting sources using [1], [2], etc."},
        {"role":"user","content":f"Context:\n{context}\n\nQuestion: {question}"}
    ])
    return {"answer": response.choices[0].message.content, "citations": [{"source":m["source"],"score":round(m["score"],4)} for m in matches], "abstained": False}
