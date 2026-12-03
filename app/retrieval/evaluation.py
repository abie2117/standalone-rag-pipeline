from __future__ import annotations

from collections.abc import Sequence


def recall_at_k(retrieved_sources: Sequence[str], relevant_sources: set[str], k: int) -> float:
    """Fraction of relevant sources found in the first k retrieved results."""
    if not relevant_sources:
        return 1.0
    found = set(retrieved_sources[:k]) & relevant_sources
    return len(found) / len(relevant_sources)


def reciprocal_rank(retrieved_sources: Sequence[str], relevant_sources: set[str]) -> float:
    """Reciprocal rank of the first relevant source (zero when none is found)."""
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in relevant_sources:
            return 1.0 / rank
    return 0.0
