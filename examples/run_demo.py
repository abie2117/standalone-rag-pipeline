"""Run a small live RAG walkthrough using the bundled employee handbook.

Requires OPENAI_API_KEY. Run from the repository root:
    python examples/run_demo.py
"""
import json
import os
from pathlib import Path

# Keep this walkthrough isolated from the user's normal local index.
demo_store = Path("data/demo_vectors.json")
demo_store.parent.mkdir(parents=True, exist_ok=True)
if demo_store.exists():
    demo_store.unlink()
os.environ["VECTOR_STORE_PATH"] = str(demo_store)

from app.ingestion.loaders import load_document
from app.pipeline import answer_question, ingest_text


def main() -> None:
    source = "sample_docs/handbook.md"
    text = load_document(source)
    chunks = ingest_text(text, source)
    print(f"Indexed {chunks} chunks from {source}.")
    questions = [
        "How far in advance should employees submit planned leave requests?",
        "What must a business expense include?",
        "What is the company's parental leave policy?",
    ]
    for question in questions:
        result = answer_question(question)
        print("\n" + "=" * 72)
        print(f"QUESTION: {question}")
        print(f"ANSWER: {result['answer']}")
        print("CITATIONS: " + json.dumps(result["citations"], indent=2))
        print(f"ABSTAINED: {result['abstained']}")


if __name__ == "__main__":
    main()
