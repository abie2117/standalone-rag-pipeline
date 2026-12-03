from app.retrieval.vector_store import LocalVectorStore


def test_hybrid_search_rewards_matching_terms(tmp_path):
    store = LocalVectorStore(str(tmp_path / "vectors.json"))
    store.add_documents([
        {"text": "supplier invoice payment terms", "source": "a", "embedding": [1.0, 0.0]},
        {"text": "garden planting schedule", "source": "b", "embedding": [1.0, 0.0]},
    ])

    results = store.similarity_search(
        [1.0, 0.0], top_k=2, query_text="supplier invoice"
    )

    assert results[0]["source"] == "a"
    assert results[0]["score"] > results[1]["score"]


def test_semantic_search_remains_available_without_query_text(tmp_path):
    store = LocalVectorStore(str(tmp_path / "vectors.json"))
    store.add_documents([
        {"text": "alpha", "source": "a", "embedding": [1.0, 0.0]},
        {"text": "beta", "source": "b", "embedding": [0.0, 1.0]},
    ])

    assert store.similarity_search([1.0, 0.0], top_k=1)[0]["source"] == "a"
