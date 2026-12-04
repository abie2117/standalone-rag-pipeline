from types import SimpleNamespace

import app.embeddings.service as embedding_module
import app.generation.answer as answer_module


class FakeModels:
    def __init__(self, embedding_response=None, generation_response=None):
        self.embedding_response = embedding_response
        self.generation_response = generation_response
        self.embedding_call = None
        self.generation_call = None

    def embed_content(self, **kwargs):
        self.embedding_call = kwargs
        return self.embedding_response

    def generate_content(self, **kwargs):
        self.generation_call = kwargs
        return self.generation_response


class FakeClient:
    def __init__(self, models):
        self.models = models


def test_gemini_embeddings_are_1536_dimensional_and_normalized(monkeypatch):
    values = [3.0, 4.0] + [0.0] * 1534
    models = FakeModels(
        embedding_response=SimpleNamespace(
            embeddings=[SimpleNamespace(values=values)]
        )
    )
    monkeypatch.setattr(embedding_module, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        embedding_module.genai, "Client", lambda api_key: FakeClient(models)
    )

    service = embedding_module.EmbeddingService()
    vectors = service.embed(["A document chunk"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 1536
    assert vectors[0][0] == 0.6
    assert vectors[0][1] == 0.8
    assert models.embedding_call["model"] == "gemini-embedding-001"
    assert models.embedding_call["config"].output_dimensionality == 1536
    assert models.embedding_call["config"].task_type == "RETRIEVAL_DOCUMENT"


def test_gemini_embeddings_use_query_task_type(monkeypatch):
    models = FakeModels(
        embedding_response=SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0] * 1536)]
        )
    )
    monkeypatch.setattr(embedding_module, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        embedding_module.genai, "Client", lambda api_key: FakeClient(models)
    )

    embedding_module.EmbeddingService().embed(
        ["A user question"], task_type="RETRIEVAL_QUERY"
    )

    assert models.embedding_call["config"].task_type == "RETRIEVAL_QUERY"


def test_gemini_answer_uses_grounded_context_and_returns_citations(monkeypatch):
    models = FakeModels(
        generation_response=SimpleNamespace(
            text="The system stores vectors in PostgreSQL [1]."
        )
    )
    monkeypatch.setattr(answer_module, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        answer_module.genai, "Client", lambda api_key: FakeClient(models)
    )

    result = answer_module.AnswerGenerator().answer(
        "Where are vectors stored?",
        [{"source": "architecture.md", "text": "Vectors are stored in PostgreSQL.", "score": 0.91}],
    )

    assert result["answer"] == "The system stores vectors in PostgreSQL [1]."
    assert result["citations"] == [{"source": "architecture.md", "score": 0.91}]
    assert result["abstained"] is False
    assert models.generation_call["model"] == "gemini-3.8-flash"
    assert "Vectors are stored in PostgreSQL." in models.generation_call["contents"]
    assert models.generation_call["config"].temperature == 0


def test_gemini_answer_abstains_without_retrieved_context(monkeypatch):
    models = FakeModels()
    monkeypatch.setattr(answer_module, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        answer_module.genai, "Client", lambda api_key: FakeClient(models)
    )

    result = answer_module.AnswerGenerator().answer("Unknown question", [])

    assert result["abstained"] is True
    assert result["citations"] == []
    assert models.generation_call is None
