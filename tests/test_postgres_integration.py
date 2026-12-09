from __future__ import annotations

import json
from pathlib import Path

import psycopg
from psycopg.conninfo import conninfo_to_dict
import pytest

from app.embeddings.service import EmbeddingService
from app.retrieval.evaluation import evaluate_retrieval
from app.retrieval.evaluation_db import (
    isolated_evaluation_schema,
    require_dedicated_database_url,
)
from app.retrieval.postgres_store import PostgresVectorStore


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "tests" / "fixtures" / "postgres_retrieval_quality.json"

# Intentionally required at collection time: no skip and no DATABASE_URL fallback.
TEST_DATABASE_URL = require_dedicated_database_url(
    "TEST_DATABASE_URL", r"(test|eval)"
)


@pytest.fixture
def postgres_store():
    with isolated_evaluation_schema(TEST_DATABASE_URL, "rag_test") as scoped_url:
        store = PostgresVectorStore(scoped_url)
        store.ensure_schema()
        yield store, scoped_url


def test_real_postgres_creates_vector_schema_and_round_trips_1536_dimensions(
    postgres_store,
):
    store, scoped_url = postgres_store
    embedding_service = EmbeddingService()
    vector = embedding_service.embed(["supplier invoice due date"])[0]
    store.add_documents([
        {
            "source": "invoice-policy.md",
            "text": "Supplier invoices are payable within 30 days.",
            "embedding": vector,
        }
    ])

    with psycopg.connect(scoped_url) as connection:
        extension = connection.execute(
            "SELECT extname FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        dimensions = connection.execute(
            "SELECT vector_dims(embedding) FROM document_chunks"
        ).fetchone()

    assert extension == ("vector",)
    assert dimensions == (1536,)


def test_real_postgres_hybrid_search_returns_source_and_passage(postgres_store):
    store, _ = postgres_store
    embedding_service = EmbeddingService()
    documents = [
        ("invoice-policy.md", "Supplier invoices are payable within 30 calendar days."),
        ("leave-policy.md", "Employees request planned annual leave from their manager."),
        ("recycling-guide.md", "Paper recycling is collected every Friday."),
    ]
    store.add_documents([
        {
            "source": source,
            "text": text,
            "embedding": embedding_service.embed([text])[0],
        }
        for source, text in documents
    ])

    query = "How long do suppliers have to pay an invoice?"
    results = store.similarity_search(
        embedding_service.embed([query])[0], top_k=3, query_text=query
    )

    assert results
    assert any(item["source"] == "invoice-policy.md" for item in results)
    assert all(item["text"] for item in results)
    assert all(isinstance(item["score"], float) for item in results)


def test_real_postgres_empty_table_returns_no_results(postgres_store):
    store, _ = postgres_store
    results = store.similarity_search(
        EmbeddingService().embed(["unindexed query"])[0],
        top_k=3,
        query_text="unindexed query",
    )
    assert results == []


def test_real_postgres_evaluates_the_shared_72_query_dataset(postgres_store):
    store, _ = postgres_store
    payload = json.loads(DATASET.read_text(encoding="utf-8"))
    metrics = evaluate_retrieval(
        store,
        EmbeddingService(),
        payload["corpus"],
        payload["cases"],
        top_k=3,
    )

    assert len(payload["corpus"]) == 24
    assert len(payload["cases"]) == 72
    assert sum(len(case["relevant_sources"]) > 1 for case in payload["cases"]) == 12
    assert metrics["queries_evaluated"] == 72
    assert len(metrics["per_query"]) == 72
    for name in ("precision_at_k", "recall_at_k", "mrr", "hit_rate_at_k"):
        assert 0.0 <= metrics[name] <= 1.0


def test_test_database_url_is_required_and_never_falls_back_to_database_url(
    monkeypatch,
):
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/production"
    )
    with pytest.raises(RuntimeError, match="never falls back to DATABASE_URL"):
        require_dedicated_database_url("TEST_DATABASE_URL", r"(test|eval)")


def test_test_database_url_must_be_marked_as_test_or_evaluation(monkeypatch):
    monkeypatch.setenv(
        "TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/production"
    )
    with pytest.raises(RuntimeError, match="dedicated database"):
        require_dedicated_database_url("TEST_DATABASE_URL", r"(test|eval)")



def test_isolated_evaluation_schema_is_removed_after_use():
    with isolated_evaluation_schema(TEST_DATABASE_URL, "rag_cleanup") as scoped_url:
        options = conninfo_to_dict(scoped_url).get("options", "")
        schema_name = options.split("search_path=", 1)[1].split(",", 1)[0]
        with psycopg.connect(scoped_url) as connection:
            connection.execute("CREATE TABLE cleanup_probe (id INTEGER)")
            exists = connection.execute(
                "SELECT EXISTS (SELECT 1 FROM information_schema.schemata WHERE schema_name = %s)",
                (schema_name,),
            ).fetchone()[0]
            assert exists is True

    with psycopg.connect(TEST_DATABASE_URL) as connection:
        exists_after = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM information_schema.schemata WHERE schema_name = %s)",
            (schema_name,),
        ).fetchone()[0]
    assert exists_after is False
