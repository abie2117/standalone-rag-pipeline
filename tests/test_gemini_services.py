import math

from app.embeddings.service import EmbeddingService
from app.generation.answer import ABSTENTION, AnswerGenerator


def test_local_embeddings_are_deterministic_and_1536_dimensional():
    service = EmbeddingService()
    first = service.embed(["Supplier invoice payment terms"])[0]
    second = service.embed(["Supplier invoice payment terms"])[0]

    assert len(first) == 1536
    assert first == second
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0)


def test_local_embeddings_reward_shared_terms():
    service = EmbeddingService()
    query = service.embed(["supplier invoice payment"])[0]
    related = service.embed(["supplier invoice payment due date"])[0]
    unrelated = service.embed(["garden planting schedule"])[0]

    def cosine(left, right):
        return sum(a * b for a, b in zip(left, right, strict=True))

    assert cosine(query, related) > cosine(query, unrelated)


def test_retrieval_only_answer_returns_passages_and_citations():
    result = AnswerGenerator().answer(
        "Where are invoices stored?",
        [{"source": "finance.md", "text": "Invoices are stored in PostgreSQL.", "score": 0.88}],
    )

    assert result["mode"] == "retrieval_only"
    assert "Invoices are stored in PostgreSQL." in result["answer"]
    assert result["citations"] == [{"source": "finance.md", "score": 0.88}]
    assert result["abstained"] is False


def test_retrieval_only_answer_abstains_without_context():
    assert AnswerGenerator().answer("Unknown question", []) == {
        "answer": ABSTENTION,
        "citations": [],
        "abstained": True,
        "mode": "retrieval_only",
        "generation_attempted": False,
        "abstention_reason": "no_relevant_passages",
        "fallback_reason": None,
    }
