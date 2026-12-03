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

## Quick start: offline demo (no API key)

The deterministic offline walkthrough demonstrates section ingestion, feature-hash embeddings, hybrid semantic/lexical ranking, citations, and abstention without calling an LLM or external API:

```bash
python examples/run_offline_demo.py
```

**Important:** offline answers are deterministic demonstration fixtures, not LLM-generated responses. The feature-hash embedding is for reproducibility and education, not a substitute for a trained embedding model or a production retrieval benchmark.

## Live API setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. Never commit secrets.

Start the API:

```bash
uvicorn app.main:app --reload
```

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

## Live end-to-end walkthrough

With dependencies installed and `OPENAI_API_KEY` configured, run:

```bash
python examples/run_demo.py
```

The script loads the Markdown handbook, chunks and embeds it, indexes it in an isolated `data/demo_vectors.json` store, then asks two questions and prints generated answers and citations. Live execution uses the configured OpenAI embedding and chat models and may incur API usage.

## Configuration

- `OPENAI_API_KEY`
- `OPENAI_CHAT_MODEL` (default: `gpt-4o-mini`)
- `OPENAI_EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- `VECTOR_STORE_PATH` (default: `./data/vectors.json`)
- `SIMILARITY_THRESHOLD` (default: `0.25`)

## Tests and evaluation

```bash
python -m pytest -q
```

Tests include a small deterministic retrieval fixture and abstention checks. The fixture is a smoke test, not a representative benchmark; expand it with domain documents, hard negatives, paraphrases, and independently reviewed relevance labels before drawing conclusions about real-world retrieval quality.

## Storage and production notes

The JSON store is not safe for concurrent multi-worker writes. The supplied pgvector schema uses 1536 dimensions for `text-embedding-3-small`; configure the database adapter and dimensions consistently before deployment. The demo API accepts local paths and should be replaced with controlled uploads, size limits, and path validation in production. Azure OpenAI is not currently wired as a provider.

## Scope

This is an independently engineered portfolio project, not a claim of production deployment. Evaluate retrieval quality, citation correctness, and abstention behavior with a representative document set before production use.
