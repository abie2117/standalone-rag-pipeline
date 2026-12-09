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


DEFAULT_DATASET = ROOT / "tests" / "fixtures" / "retrieval_quality.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate deterministic local hybrid retrieval against labeled queries."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be greater than zero")

    payload = json.loads(args.dataset.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="rag-retrieval-eval-") as directory:
        store = LocalVectorStore(str(Path(directory) / "evaluation.json"))
        metrics = evaluate_retrieval(
            store,
            EmbeddingService(),
            payload["corpus"],
            payload["cases"],
            top_k=args.k,
        )

    print(json.dumps({
        "evaluation": "offline_local_hybrid_retrieval",
        "dataset": str(args.dataset.relative_to(ROOT))
        if args.dataset.is_relative_to(ROOT) else str(args.dataset),
        "corpus_documents": len(payload["corpus"]),
        **metrics,
        "note": (
            "Offline baseline only: this uses LocalVectorStore, not the deployed "
            "PostgreSQL/pgvector service. It does not measure Groq answer quality."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
