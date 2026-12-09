from __future__ import annotations

from collections.abc import Sequence


def precision_at_k(
    retrieved_sources: Sequence[str], relevant_sources: set[str], k: int
) -> float:
    """Fraction of the first k result slots occupied by relevant sources."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sources:
        return 0.0
    found = set(retrieved_sources[:k]) & relevant_sources
    return len(found) / k


def recall_at_k(
    retrieved_sources: Sequence[str], relevant_sources: set[str], k: int
) -> float:
    """Fraction of all relevant sources found in the first k results."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sources:
        return 1.0
    found = set(retrieved_sources[:k]) & relevant_sources
    return len(found) / len(relevant_sources)


def reciprocal_rank(
    retrieved_sources: Sequence[str], relevant_sources: set[str]
) -> float:
    """Reciprocal rank of the first relevant source (zero when none is found)."""
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in relevant_sources:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    store, embedding_service, corpus: list[dict], cases: list[dict], top_k: int = 5
) -> dict:
    """Run labeled queries against a supplied store and return macro-averaged metrics.

    The caller owns store creation and corpus isolation. Sources are the evaluation
    labels, so each query's relevant_sources must name source values in the corpus.
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not cases:
        raise ValueError("At least one evaluation case is required")

    store.add_documents(
        [
            {
                "text": item["text"],
                "source": item["source"],
                "embedding": embedding_service.embed([item["text"]])[0],
            }
            for item in corpus
        ]
    )

    precisions, recalls, ranks = [], [], []
    for case in cases:
        query_vector = embedding_service.embed([case["query"]])[0]
        results = store.similarity_search(
            query_vector, top_k=top_k, query_text=case["query"]
        )
        sources = [item["source"] for item in results]
        relevant = set(case["relevant_sources"])
        precisions.append(precision_at_k(sources, relevant, top_k))
        recalls.append(recall_at_k(sources, relevant, top_k))
        ranks.append(reciprocal_rank(sources, relevant))

    count = len(cases)
    return {
        "queries_evaluated": count,
        "top_k": top_k,
        "precision_at_k": sum(precisions) / count,
        "recall_at_k": sum(recalls) / count,
        "mrr": sum(ranks) / count,
    }
