import json
from types import SimpleNamespace

from app.generation.answer import ABSTENTION, AnswerGenerator


CONTEXTS = [
    {
        "source": "finance.md",
        "text": "Invoices are stored in PostgreSQL.",
        "score": 0.88,
    },
    {
        "source": "architecture.md",
        "text": "The vector index uses pgvector with 1536-dimensional vectors.",
        "score": 0.81,
    },
]


def _mock_response(payload):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload))
            )
        ]
    )


def _install_fake_groq(monkeypatch, payload, calls=None):
    calls = calls if calls is not None else {}

    class FakeCompletions:
        def create(self, **kwargs):
            calls.update(kwargs)
            return _mock_response(payload)

    class FakeOpenAI:
        def __init__(self, *, api_key, base_url):
            calls["api_key"] = api_key
            calls["base_url"] = base_url
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("app.generation.answer.OpenAI", FakeOpenAI)
    return calls


def test_groq_generates_grounded_answer_with_application_added_citation(monkeypatch):
    calls = {}
    _install_fake_groq(monkeypatch, {
        "abstained": False,
        "claims": [
            {"text": "Invoices are stored in PostgreSQL", "citation_indices": [1]}
        ],
    }, calls)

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
    prompt = calls["messages"][0]["content"]
    assert "answer only the supported parts" in prompt
    assert "application adds markers" in prompt


def test_groq_answers_supported_part_and_omits_unsupported_part(monkeypatch):
    _install_fake_groq(monkeypatch, {
        "abstained": False,
        "claims": [
            {
                "text": "The pipeline uses PostgreSQL.",
                "citation_indices": [1],
            },
            {
                "text": "Its vector index uses pgvector with 1536-dimensional vectors.",
                "citation_indices": [2],
            },
        ],
    })

    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Which database and vector technology does it use, and who developed it?",
        CONTEXTS,
    )

    assert result["abstained"] is False
    assert "PostgreSQL [1]" in result["answer"]
    assert "pgvector with 1536-dimensional vectors [2]" in result["answer"]
    assert "developed" not in result["answer"]
    assert result["citations"] == [
        {"source": "finance.md", "score": 0.88},
        {"source": "architecture.md", "score": 0.81},
    ]


def test_groq_abstains_when_no_claim_is_supported(monkeypatch):
    _install_fake_groq(monkeypatch, {"abstained": True, "claims": []})
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Who developed this pipeline?", CONTEXTS
    )

    assert result == {
        "answer": ABSTENTION,
        "citations": [],
        "abstained": True,
        "mode": "groq",
        "generation_attempted": True,
        "abstention_reason": "model_insufficient_evidence",
        "fallback_reason": None,
    }


def test_groq_rejects_claim_without_citations(monkeypatch):
    _install_fake_groq(monkeypatch, {
        "abstained": False,
        "claims": [{"text": "Invoices are stored in PostgreSQL.", "citation_indices": []}],
    })
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Where are invoices stored?", CONTEXTS
    )

    assert result["abstained"] is True
    assert result["citations"] == []
    assert result["abstention_reason"] == "missing_or_invalid_inline_citations"


def test_groq_rejects_out_of_range_and_boolean_citation_indices(monkeypatch):
    for index in (3, True):
        _install_fake_groq(monkeypatch, {
            "abstained": False,
            "claims": [{"text": "Invoices are stored in PostgreSQL", "citation_indices": [index]}],
        })
        result = AnswerGenerator(api_key="test-groq-key").answer(
            "Where are invoices stored?", CONTEXTS
        )
        assert result["abstained"] is True
        assert result["citations"] == []
        assert result["abstention_reason"] == "missing_or_invalid_inline_citations"


def test_groq_rejects_claim_text_with_model_authored_citation_markers(monkeypatch):
    _install_fake_groq(monkeypatch, {
        "abstained": False,
        "claims": [{"text": "Invoices are stored in PostgreSQL [1]", "citation_indices": [1]}],
    })
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Where are invoices stored?", CONTEXTS
    )
    assert result["abstained"] is True
    assert result["abstention_reason"] == "missing_or_invalid_inline_citations"


def test_groq_rejects_multiple_sentences_in_one_claim(monkeypatch):
    _install_fake_groq(monkeypatch, {
        "abstained": False,
        "claims": [{
            "text": "Invoices are stored in PostgreSQL. Payment terms are 30 days.",
            "citation_indices": [1],
        }],
    })
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Where are invoices stored?", CONTEXTS
    )
    assert result["abstained"] is True
    assert result["abstention_reason"] == "missing_or_invalid_inline_citations"


def test_groq_rejects_duplicate_citation_indices(monkeypatch):
    _install_fake_groq(monkeypatch, {
        "abstained": False,
        "claims": [{"text": "Invoices are stored in PostgreSQL", "citation_indices": [1, 1]}],
    })
    result = AnswerGenerator(api_key="test-groq-key").answer(
        "Where are invoices stored?", CONTEXTS
    )
    assert result["abstained"] is True


def test_retrieval_only_abstention_identifies_missing_passages():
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


def test_retrieval_only_mode_when_groq_key_is_missing():
    result = AnswerGenerator(api_key="").answer(
        "Where are invoices stored?", CONTEXTS
    )

    assert result["mode"] == "retrieval_only"
    assert "Invoices are stored in PostgreSQL." in result["answer"]
    assert len(result["citations"]) == 2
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
