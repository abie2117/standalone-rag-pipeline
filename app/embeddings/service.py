from openai import OpenAI
from app.config import OPENAI_API_KEY, EMBEDDING_MODEL

class EmbeddingService:
    def __init__(self):
        if not OPENAI_API_KEY: raise RuntimeError('Set OPENAI_API_KEY in .env')
        self.client=OpenAI(api_key=OPENAI_API_KEY)
    def embed(self,texts:list[str])->list[list[float]]:
        response=self.client.embeddings.create(model=EMBEDDING_MODEL,input=texts)
        return [item.embedding for item in response.data]
