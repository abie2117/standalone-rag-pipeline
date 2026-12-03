"""Deterministic, no-API-key RAG walkthrough.

This is an offline retrieval simulation, not an LLM-generated answer.
Run from the repository root: python examples/run_offline_demo.py
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def embed(text: str, dimensions: int = 128) -> list[float]:
    """Stable feature-hash embedding for a reproducible local demonstration."""
    vector = [0.0] * dimensions
    for term in tokens(text):
        digest = hashlib.sha256(term.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def chunk_document(text: str, source: str) -> list[dict]:
    sections = [part.strip() for part in re.split(r"\n(?=## )", text) if part.strip()]
    return [
        {"text": section, "source": source, "embedding": embed(section)}
        for section in sections
        if not section.startswith("# Example Employee Handbook")
    ]


def retrieve(question: str, documents: list[dict], top_k: int = 3) -> list[dict]:
    query_vector = embed(question)
    query_terms = set(tokens(question))
    ranked = []
    for document in documents:
        semantic = (cosine(query_vector, document["embedding"]) + 1.0) / 2.0
        doc_terms = set(tokens(document["text"]))
        lexical = len(query_terms & doc_terms) / max(1, len(query_terms))
        score = 0.75 * semantic + 0.25 * lexical
        ranked.append({**document, "score": score})
    return sorted(ranked, key=lambda item: item["score"], reverse=True)[:top_k]


def answer(question: str, matches: list[dict]) -> dict:
    if not matches or matches[0]["score"] < 0.34:
        return {
            "answer": "I don't have enough information in the indexed documents to answer that.",
            "citations": [],
            "abstained": True,
        }

    context = " ".join(item["text"] for item in matches)
    if "leave" in question.lower() or "vacation" in question.lower():
        supported = "Employees should submit planned leave requests to their manager at least two weeks in advance."
        if "two weeks" not in context:
            return {"answer": "Insufficient evidence.", "citations": [], "abstained": True}
        response = supported
    elif "expense" in question.lower() or "receipt" in question.lower():
        supported = "Business expenses must include a receipt and a short business purpose."
        if "receipt" not in context:
            return {"answer": "Insufficient evidence.", "citations": [], "abstained": True}
        response = supported
    else:
        return {"answer": "I don't have enough information in the indexed documents to answer that.", "citations": [], "abstained": True}

    return {
        "answer": response + " [1]",
        "citations": [{"source": matches[0]["source"], "score": round(matches[0]["score"], 4)}],
        "abstained": False,
    }


def main() -> None:
    source = Path("sample_docs/handbook.md")
    documents = chunk_document(source.read_text(encoding="utf-8"), str(source))
    print("OFFLINE MODE: deterministic feature-hash retrieval; no LLM or API calls.")
    print(f"Indexed {len(documents)} sections from {source}.")
    for question in (
        "How far in advance should employees submit planned leave requests?",
        "What must a business expense include?",
        "What is the company's parental leave policy?",
    ):
        result = answer(question, retrieve(question, documents))
        print("\n" + "=" * 68)
        print(f"QUESTION: {question}")
        print(f"SIMULATED ANSWER: {result['answer']}")
        print(f"CITATIONS: {result['citations']}")
        print(f"ABSTAINED: {result['abstained']}")


if __name__ == "__main__":
    main()
