import math

from google import genai
from google.genai import types

from app.config import (
    EMBEDDING_DIMENSIONS,
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
)


class EmbeddingService:
    """Gemini text embeddings normalized for cosine similarity in pgvector."""

    def __init__(self):
        if not GEMINI_API_KEY:
            raise RuntimeError("Set GEMINI_API_KEY in the service environment.")
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def embed(
        self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        if not texts:
            return []

        response = self.client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSIONS,
            ),
        )

        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise RuntimeError("Gemini returned an unexpected number of embeddings.")

        vectors: list[list[float]] = []
        for embedding in embeddings:
            values = [float(value) for value in embedding.values]
            if len(values) != EMBEDDING_DIMENSIONS:
                raise RuntimeError(
                    f"Expected {EMBEDDING_DIMENSIONS}-dimension embeddings; "
                    f"received {len(values)}."
                )

            # gemini-embedding-001 requires normalization when dimensions are
            # reduced from its 3072-dimensional default.
            magnitude = math.sqrt(sum(value * value for value in values))
            if magnitude == 0:
                raise RuntimeError("Gemini returned a zero-length embedding.")
            vectors.append([value / magnitude for value in values])

        return vectors
