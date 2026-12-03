from app.config import SIMILARITY_THRESHOLD

def retrieve(store,query_embedding,top_k=5):
    results=store.similarity_search(query_embedding,top_k=top_k)
    return [item for item in results if item['score']>=SIMILARITY_THRESHOLD]
