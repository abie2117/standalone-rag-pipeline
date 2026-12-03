import json
import os
import re

import numpy as np


def _terms(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.lower()))


class LocalVectorStore:
    """JSON-backed development store with hybrid semantic/lexical ranking.

    This lightweight store is for local demos and tests, not concurrent production
    workloads. Use PostgreSQL/pgvector plus a lexical index for production.
    """

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as file:
                json.dump([], file)

    def add_documents(self, documents):
        with open(self.path, encoding="utf-8") as file:
            data = json.load(file)
        data.extend(documents)
        with open(self.path, "w", encoding="utf-8") as file:
            json.dump(data, file)

    def similarity_search(self, query_embedding, top_k=5, query_text=None):
        with open(self.path, encoding="utf-8") as file:
            documents = json.load(file)

        query = np.asarray(query_embedding, dtype=float)
        query_norm = np.linalg.norm(query)
        query_terms = _terms(query_text or "")
        scored = []

        for document in documents:
            vector = np.asarray(document["embedding"], dtype=float)
            denominator = query_norm * np.linalg.norm(vector)
            cosine = float(np.dot(query, vector) / denominator) if denominator else 0.0
            semantic_score = (cosine + 1.0) / 2.0

            if query_terms:
                document_terms = _terms(document["text"])
                lexical_score = len(query_terms & document_terms) / len(query_terms)
                score = 0.75 * semantic_score + 0.25 * lexical_score
            else:
                score = semantic_score

            scored.append({**document, "score": score})

        return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]
