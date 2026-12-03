# Standalone RAG Pipeline

A Python/FastAPI retrieval-augmented generation service demonstrating document ingestion, chunking, OpenAI embeddings, hybrid retrieval, relevance filtering, grounded answers, citations, and abstention.

## Architecture

1. Load PDF, Markdown, and text documents.
2. Split documents into overlapping chunks while retaining source metadata.
3. Create OpenAI embeddings.
4. Rank candidates with a weighted combination of cosine similarity and lexical term overlap.
5. Apply a configurable relevance threshold before generation.
6. Generate an answer grounded in retrieved context and return source references; abstain when no context passes the threshold.

The local JSON vector store is deliberately lightweight for a portfolio demo. The SQL schema provides a starting point for PostgreSQL/pgvector; production hybrid retrieval should combine pgvector with PostgreSQL full-text search or a dedicated search engine and evaluate the weighting on a representative dataset.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Set `OPENAI_API_KEY` in `.env`. Never commit secrets.

## API

- `GET /` — service health
- `POST /ingest` — provide either `text` or a local `path`; supported file extensions are PDF, Markdown, and TXT
- `POST /ask` — ask a question against indexed content

Example ingestion request:

```json
{"text":"Refunds are processed within 5 business days.","source":"policy.md"}
```

Example question request:

```json
{"question":"How long do refunds take?"}
```

## Configuration

- `OPENAI_API_KEY`
- `OPENAI_CHAT_MODEL` (default: `gpt-4o-mini`)
- `OPENAI_EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- `VECTOR_STORE_PATH` (default: `./data/vectors.json`)
- `SIMILARITY_THRESHOLD` (default: `0.25`)

The pipeline initializes provider clients lazily, so importing the API and running local retrieval tests does not require an API key. Live ingestion and answer generation do require credentials.

## End-to-end walkthrough

The repository includes a live walkthrough using the bundled employee handbook. After installing dependencies and configuring `OPENAI_API_KEY`, run from the repository root:

```bash
python examples/run_demo.py
```

The script loads the Markdown handbook, chunks and embeds it, indexes it in an isolated `data/demo_vectors.json` store, then asks two answerable questions and prints generated answers and source citations. It resets only this dedicated demo index on each run; it does not modify `data/vectors.json`. Live execution uses the configured OpenAI embedding and chat models and may incur API usage.

## Offline retrieval evaluation

A small, deterministic evaluation fixture lives at `tests/fixtures/retrieval_eval.json`. Tests measure source-level Recall@3 and mean reciprocal rank (MRR) over three illustrative questions, and check citation metadata and the no-context abstention path without making API calls.

This is a smoke-test dataset, not a representative benchmark. Its perfect fixture score only confirms that the current ranking implementation handles these known examples; it does not establish real-world retrieval quality. Expand the dataset with representative documents, difficult negatives, paraphrases, and independently reviewed relevance labels before comparing retrieval configurations.

Run tests with:

```bash
python -m pytest -q
```

## Storage and production notes

The JSON store is not safe for concurrent multi-worker writes. The supplied pgvector schema uses 1536 dimensions for `text-embedding-3-small`; configure the database adapter and dimensions consistently before deployment. The demo API accepts local paths and should be replaced with controlled uploads, size limits, and path validation in production. Azure OpenAI is not currently wired as a provider.

## Scope

This is an independently engineered portfolio project, not a claim of production deployment. Evaluate retrieval quality, citation correctness, and abstention behavior with a representative document set before production use.
