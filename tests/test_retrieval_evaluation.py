import json
from pathlib import Path

import pytest

from app.embeddings.service import EmbeddingService
from app.generation.answer import ABSTENTION, AnswerGenerator
from app.retrieval.evaluation import (
    evaluate_retrieval,
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.retrieval.vector_store import LocalVectorStore


DATASET = Path(__file__).parent / "fixtures" / "retrieval_eval.json"
QUALITY_DATASET = Path(__file__).parent / "fixtures" / "retrieval_quality.json"
SHARED_DATASET = Path(__file__).parent / "fixtures" / "postgres_retrieval_quality.json"


def test_retrieval_evaluation_dataset_meets_baseline(tmp_path):
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    recalls, ranks = [], []

    for case in cases:
        store = LocalVectorStore(str(tmp_path / f"{case['query'][:8]}.json"))
        store.add_documents(case["documents"])
        results = store.similarity_search(
            case["query_embedding"], top_k=3, query_text=case["query"]
        )
        sources = [item["source"] for item in results]
        relevant = set(case["relevant_sources"])
        recalls.append(recall_at_k(sources, relevant, 3))
        ranks.append(reciprocal_rank(sources, relevant))

    assert sum(recalls) / len(recalls) == 1.0
    assert sum(ranks) / len(ranks) >= 0.8


def test_precision_recall_and_mrr_calculations():
    retrieved = ["irrelevant.md", "target.md", "other.md"]
    relevant = {"target.md"}
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert hit_rate_at_k(retrieved, relevant, 3) == 1.0
    assert hit_rate_at_k(["other.md"], relevant, 1) == 0.0


def test_retrieval_metrics_handle_missing_relevant_sources():
    assert precision_at_k(["a", "b"], {"c"}, 2) == 0.0
    assert recall_at_k(["a", "b"], {"c"}, 2) == 0.0
    assert reciprocal_rank(["a", "b"], {"c"}) == 0.0
    assert hit_rate_at_k(["a", "b"], {"c"}, 2) == 0.0
    assert recall_at_k([], set(), 3) == 1.0


def test_retrieval_metrics_reject_non_positive_k():
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError):
        hit_rate_at_k(["a"], {"a"}, 0)


def test_labeled_quality_dataset_runs_with_real_embedding_service(tmp_path):
    payload = json.loads(QUALITY_DATASET.read_text(encoding="utf-8"))
    store = LocalVectorStore(str(tmp_path / "quality.json"))
    metrics = evaluate_retrieval(
        store,
        EmbeddingService(),
        payload["corpus"],
        payload["cases"],
        top_k=3,
    )

    assert metrics["queries_evaluated"] == len(payload["cases"])
    assert metrics["top_k"] == 3
    for name in ("precision_at_k", "recall_at_k", "mrr", "hit_rate_at_k"):
        assert 0.0 <= metrics[name] <= 1.0


def test_answer_generator_abstains_without_context():
    assert AnswerGenerator().answer("What is the policy?", []) == {
        "answer": ABSTENTION,
        "citations": [],
        "abstained": True,
        "mode": "retrieval_only",
        "generation_attempted": False,
        "abstention_reason": "no_relevant_passages",
        "fallback_reason": None,
    }


def test_answer_generator_returns_citations_for_supplied_context():
    result = AnswerGenerator().answer(
        "When are invoices due?",
        [{"text": "Payable within 30 days.", "source": "finance-handbook.md", "score": 0.91}],
    )

    assert result["abstained"] is False
    assert result["citations"] == [{"source": "finance-handbook.md", "score": 0.91}]
    assert "Payable within 30 days." in result["answer"]



def test_shared_dataset_has_24_documents_72_queries_and_multi_passage_labels():
    payload = json.loads(SHARED_DATASET.read_text(encoding="utf-8"))
    assert len(payload["corpus"]) == 24
    assert len(payload["cases"]) == 72
    assert sum(len(case["relevant_sources"]) > 1 for case in payload["cases"]) == 12
    known_sources = {item["source"] for item in payload["corpus"]}
    assert all(
        set(case["relevant_sources"]).issubset(known_sources)
        for case in payload["cases"]
    )


def test_local_evaluation_reports_all_metrics_and_per_query_results(tmp_path):
    payload = json.loads(SHARED_DATASET.read_text(encoding="utf-8"))
    store = LocalVectorStore(str(tmp_path / "shared.json"))
    metrics = evaluate_retrieval(
        store, EmbeddingService(), payload["corpus"], payload["cases"], top_k=3
    )
    assert metrics["queries_evaluated"] == 72
    assert len(metrics["per_query"]) == 72
    for name in ("precision_at_k", "recall_at_k", "mrr", "hit_rate_at_k"):
        assert 0.0 <= metrics[name] <= 1.0
