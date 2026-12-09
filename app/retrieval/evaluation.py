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
    return len(set(retrieved_sources[:k]) & relevant_sources) / k


def recall_at_k(
    retrieved_sources: Sequence[str], relevant_sources: set[str], k: int
) -> float:
    """Fraction of all relevant sources found in the first k results."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sources:
        return 1.0
    return len(set(retrieved_sources[:k]) & relevant_sources) / len(relevant_sources)


def reciprocal_rank(
    retrieved_sources: Sequence[str], relevant_sources: set[str]
) -> float:
    """Reciprocal rank of the first relevant source (zero when none is found)."""
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in relevant_sources:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(
    retrieved_sources: Sequence[str], relevant_sources: set[str], k: int
) -> float:
    """Return one when at least one relevant source appears in the first k results."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    return float(bool(set(retrieved_sources[:k]) & relevant_sources))


def evaluate_retrieval(
    store, embedding_service, corpus: list[dict], cases: list[dict], top_k: int = 5
) -> dict:
    """Evaluate one labeled corpus against a supplied, caller-isolated vector store.

    The same function and fixture are used for LocalVectorStore and PostgreSQL/pgvector.
    Labels identify relevant source documents; multiple sources support multi-passage queries.
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not corpus or not cases:
        raise ValueError("Both corpus and evaluation cases must be non-empty")

    known_sources = {item["source"] for item in corpus}
    for case in cases:
        unknown = set(case["relevant_sources"]) - known_sources
        if unknown:
            raise ValueError(
                f"Query labels reference sources absent from corpus: {sorted(unknown)}"
            )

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

    precisions, recalls, ranks, hits, per_query = [], [], [], [], []
    for case in cases:
        query_vector = embedding_service.embed([case["query"]])[0]
        results = store.similarity_search(
            query_vector, top_k=top_k, query_text=case["query"]
        )
        sources = [item["source"] for item in results]
        relevant = set(case["relevant_sources"])
        precision = precision_at_k(sources, relevant, top_k)
        recall = recall_at_k(sources, relevant, top_k)
        rank = reciprocal_rank(sources, relevant)
        hit = hit_rate_at_k(sources, relevant, top_k)
        precisions.append(precision)
        recalls.append(recall)
        ranks.append(rank)
        hits.append(hit)
        per_query.append(
            {
                "query": case["query"],
                "relevant_sources": sorted(relevant),
                "retrieved_sources": sources,
                "precision_at_k": precision,
                "recall_at_k": recall,
                "reciprocal_rank": rank,
                "hit": bool(hit),
            }
        )

    count = len(cases)
    return {
        "queries_evaluated": count,
        "top_k": top_k,
        "precision_at_k": sum(precisions) / count,
        "recall_at_k": sum(recalls) / count,
        "mrr": sum(ranks) / count,
        "hit_rate_at_k": sum(hits) / count,
        "per_query": per_query,
    }
