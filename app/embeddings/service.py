import hashlib
import math
import re
from collections import Counter

from app.config import EMBEDDING_DIMENSIONS


class EmbeddingService:
    """Deterministic local feature-hash embeddings; no external API or key required.

    Unigrams and adjacent-token bigrams are signed-hashed into a fixed-size vector.
    This is a lightweight lexical baseline, not a trained semantic embedding model.
    """

    _TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

    def embed(self, texts: list[str], task_type: str | None = None) -> list[list[float]]:
        # task_type is accepted for pipeline compatibility; local hashing uses the
        # same deterministic feature space for documents and queries.
        del task_type
        return [self._embed_one(text) for text in texts]

    @classmethod
    def _embed_one(cls, text: str) -> list[float]:
        tokens = cls._TOKEN_PATTERN.findall(text.lower())
        features: Counter[str] = Counter(f"uni:{token}" for token in tokens)
        features.update(
            {f"bi:{left}_{right}": 1.5 for left, right in zip(tokens, tokens[1:])}
        )

        vector = [0.0] * EMBEDDING_DIMENSIONS
        for feature, frequency in features.items():
            digest = hashlib.blake2b(
                feature.encode("utf-8"), digest_size=8, person=b"rag-local-v1"
            ).digest()
            index = int.from_bytes(digest[:4], "big") % EMBEDDING_DIMENSIONS
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign * (1.0 + math.log(frequency))

        magnitude = math.sqrt(sum(value * value for value in vector))
        if magnitude:
            vector = [value / magnitude for value in vector]
        return vector
