from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.embeddings.service import EmbeddingService
from app.retrieval.evaluation import evaluate_retrieval
from app.retrieval.vector_store import LocalVectorStore


DEFAULT_DATASET = ROOT / "tests" / "fixtures" / "postgres_retrieval_quality.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate local hybrid retrieval against the shared labeled corpus."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be greater than zero")

    payload = json.loads(args.dataset.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="rag-local-retrieval-eval-") as directory:
        store = LocalVectorStore(str(Path(directory) / "evaluation.json"))
        metrics = evaluate_retrieval(
            store,
            EmbeddingService(),
            payload["corpus"],
            payload["cases"],
            top_k=args.k,
        )

    print(json.dumps({
        "evaluation": "local_hybrid_retrieval",
        "dataset": str(args.dataset),
        "corpus_documents": len(payload["corpus"]),
        "multi_passage_queries": sum(
            len(case["relevant_sources"]) > 1 for case in payload["cases"]
        ),
        **metrics,
        "note": (
            "Offline LocalVectorStore baseline only. This is not a PostgreSQL/pgvector "
            "or Groq answer-quality measurement."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
