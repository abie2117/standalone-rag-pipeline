from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from psycopg.conninfo import conninfo_to_dict

from app.embeddings.service import EmbeddingService
from app.retrieval.evaluation import evaluate_retrieval
from app.retrieval.evaluation_db import (
    isolated_evaluation_schema,
    require_dedicated_database_url,
)
from app.retrieval.postgres_store import PostgresVectorStore


DEFAULT_DATASET = ROOT / "tests" / "fixtures" / "postgres_retrieval_quality.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate real PostgreSQL/pgvector hybrid retrieval in an isolated schema."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k must be greater than zero")

    # Deliberately read only this dedicated variable; DATABASE_URL is never a fallback.
    database_url = require_dedicated_database_url(
        "RAG_EVAL_DATABASE_URL", r"(eval|test)"
    )
    payload = json.loads(args.dataset.read_text(encoding="utf-8"))

    with isolated_evaluation_schema(database_url, "rag_eval") as isolated_url:
        store = PostgresVectorStore(isolated_url)
        store.ensure_schema()
        metrics = evaluate_retrieval(
            store,
            EmbeddingService(),
            payload["corpus"],
            payload["cases"],
            top_k=args.k,
        )

    print(json.dumps({
        "evaluation": "postgres_pgvector_hybrid_retrieval",
        "dataset": str(args.dataset),
        "database_name": conninfo_to_dict(database_url).get("dbname"),
        "isolated_schema": True,
        "corpus_documents": len(payload["corpus"]),
        "multi_passage_queries": sum(
            len(case["relevant_sources"]) > 1 for case in payload["cases"]
        ),
        **metrics,
        "note": (
            "Real PostgreSQL/pgvector adapter evaluation using a unique temporary schema "
            "that is dropped after the run. Uses the same dataset and metric implementation "
            "as the LocalVectorStore evaluation; does not measure Groq answer quality."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
