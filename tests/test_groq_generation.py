import json
from types import SimpleNamespace

from app.generation.answer import ABSTENTION, AnswerGenerator


CONTEXTS = [
    {
        "source": "finance.md",
        "text": "Invoices are stored in PostgreSQL.",
        "score": 0.88,
    }
]


def _mock_response(payload):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload))
            )
        ]
    )


def test_groq_generates_grounded_answer_with_inline_citation(monkeypatch):
    calls = {}

    class FakeCompletions:
        def create(self, **kwargs):
            calls.update(kwargs)
            return _mock_response({
                "answer": "Invoices are stored in PostgreSQL [1].",
                "abstained": False,
                "citation_indices": [1],
            })

    class FakeOpenAI:
        def __init__(self, *, api_key, base_url):
            calls["api_key"] = api_key
            calls["base_url"] = base_url
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("app.generation.answer.OpenAI", FakeOpenAI)
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Where are invoices stored?", CONTEXTS
    )

    assert result["mode"] == "groq"
    assert result["answer"] == "Invoices are stored in PostgreSQL [1]."
    assert result["citations"] == [{"source": "finance.md", "score": 0.88}]
    assert result["abstained"] is False
    assert result["generation_attempted"] is True
    assert result["abstention_reason"] is None
    assert calls["base_url"] == "https://api.groq.com/openai/v1"
    assert calls["model"] == "openai/gpt-oss-20b"
    assert "PostgreSQL" in calls["messages"][1]["content"]
    assert "MUST end with" in calls["messages"][0]["content"]
    assert "must also appear inside the answer string" in calls["messages"][0]["content"]


def test_groq_abstains_when_context_is_missing():
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Where are invoices stored?", []
    )

    assert result == {
        "answer": ABSTENTION,
        "citations": [],
        "abstained": True,
        "mode": "groq",
        "generation_attempted": False,
        "abstention_reason": "no_relevant_passages",
        "fallback_reason": None,
    }


def test_retrieval_only_abstention_identifies_missing_passages():
    result = AnswerGenerator(api_key="").answer(
        "Where are invoices stored?", []
    )

    assert result["mode"] == "retrieval_only"
    assert result["abstention_reason"] == "no_relevant_passages"
    assert result["generation_attempted"] is False


def test_groq_abstains_when_model_says_context_is_insufficient(monkeypatch):
    class FakeCompletions:
        def create(self, **kwargs):
            return _mock_response({
                "answer": ABSTENTION,
                "abstained": True,
                "citation_indices": [],
            })

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("app.generation.answer.OpenAI", FakeOpenAI)
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "What is the invoice payment deadline?", CONTEXTS
    )

    assert result["abstained"] is True
    assert result["citations"] == []
    assert result["mode"] == "groq"
    assert result["generation_attempted"] is True
    assert result["abstention_reason"] == "model_insufficient_evidence"


def test_groq_rejects_uncited_or_invalid_citations(monkeypatch):
    class FakeCompletions:
        def create(self, **kwargs):
            return _mock_response({
                "answer": "Invoices are stored in PostgreSQL.",
                "abstained": False,
                "citation_indices": [1],
            })

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("app.generation.answer.OpenAI", FakeOpenAI)
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Where are invoices stored?", CONTEXTS
    )

    assert result["abstained"] is True
    assert result["citations"] == []
    assert result["abstention_reason"] == "missing_or_invalid_inline_citations"


def test_missing_groq_key_uses_retrieval_only_mode():
    result = AnswerGenerator(api_key="").answer(
        "Where are invoices stored?", CONTEXTS
    )

    assert result["mode"] == "retrieval_only"
    assert "Invoices are stored in PostgreSQL." in result["answer"]
    assert result["citations"] == [{"source": "finance.md", "score": 0.88}]
    assert result["abstained"] is False
    assert result["generation_attempted"] is False
    assert result["abstention_reason"] is None


def test_groq_request_failure_falls_back_to_retrieval_only(monkeypatch):
    class FakeCompletions:
        def create(self, **kwargs):
            raise RuntimeError("provider unavailable")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("app.generation.answer.OpenAI", FakeOpenAI)
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Where are invoices stored?", CONTEXTS
    )

    assert result["mode"] == "retrieval_only"
    assert "Invoices are stored in PostgreSQL." in result["answer"]
    assert result["abstained"] is False
    assert result["generation_attempted"] is True
    assert result["fallback_reason"] == "groq_provider_error"
