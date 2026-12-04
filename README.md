# Standalone RAG Pipeline

A Python/FastAPI retrieval-augmented generation service using Gemini embeddings and answer generation, PostgreSQL/pgvector persistence, hybrid retrieval, relevance filtering, grounded answers, citations, and abstention.

## Architecture

1. Accept text or supported document uploads (PDF, Markdown, TXT).
2. Extract text in memory and split it into overlapping chunks.
3. Generate document embeddings with Gemini `gemini-embedding-001` at 1536 dimensions.
4. Store chunk text, source, and vectors in PostgreSQL/pgvector when `DATABASE_URL` is configured.
5. Rank candidates using cosine similarity plus PostgreSQL full-text ranking.
6. Generate answers with Gemini `gemini-3.8-flash`, grounded only in retrieved context.
7. Return source references and abstain when no context passes the relevance threshold.

## Quick start: offline demo (no API key)

The deterministic offline walkthrough demonstrates section ingestion, feature-hash embeddings, hybrid semantic/lexical ranking, citations, and abstention without calling an LLM or external API:

```bash
python examples/run_offline_demo.py
```

**Important:** offline answers are deterministic demonstration fixtures, not LLM-generated responses. Feature-hash embeddings are for reproducibility and education, not a substitute for a trained embedding model or a production retrieval benchmark.

## Gemini API setup

Create an API key in Google AI Studio and keep it private. Do not commit it to GitHub.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`. The defaults are:

- `GEMINI_CHAT_MODEL=gemini-3.8-flash`
- `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`
- Embedding dimensions: 1536, matching the PostgreSQL `VECTOR(1536)` column.

The embedding service uses `RETRIEVAL_DOCUMENT` for indexed chunks and `RETRIEVAL_QUERY` for user questions. Reduced-dimensional `gemini-embedding-001` vectors are normalized before storage and search.

Start the API:

```bash
uvicorn app.main:app --reload
```

- `GET /` — health check
- `POST /ingest` — ingest a bounded text payload
- `POST /ingest/file` — upload a PDF, Markdown, or TXT file as multipart form data
- `POST /ask` — ask a question against indexed content

## API protection and upload limits

Set `RAG_API_KEY` to require an `X-API-Key` header on both ingestion and question endpoints. Leave it unset for local development. On Render, add it as a secret environment variable in the service settings; do not put the value in source control.

- `MAX_UPLOAD_BYTES` defaults to 10 MiB.
- `MAX_TEXT_CHARACTERS` defaults to 100,000 characters.
- Uploads are parsed in memory; arbitrary server filesystem paths are not accepted by the HTTP API.
- Only PDF, Markdown, and TXT extensions are accepted. Encrypted PDFs and non-UTF-8 text files are rejected.
- The API returns generic service errors rather than exposing internal exception details.

## Configuration

- `GEMINI_API_KEY` — required for live embeddings and generated answers.
- `GEMINI_CHAT_MODEL` (default: `gemini-3.8-flash`).
- `GEMINI_EMBEDDING_MODEL` (default: `gemini-embedding-001`).
- Embedding dimensions are fixed at 1536 to match the database schema.
- `DATABASE_URL` (optional; when set, use PostgreSQL/pgvector).
- `VECTOR_STORE_PATH` (default: `./data/vectors.json`; used only when DATABASE_URL is unset).
- `SIMILARITY_THRESHOLD` (default: `0.25`).
- `RAG_API_KEY` (optional API-key protection).
- `MAX_UPLOAD_BYTES` (default: `10485760`).
- `MAX_TEXT_CHARACTERS` (default: `100000`).

## Tests and evaluation

```bash
python -m pytest -q
```

The suite includes deterministic retrieval fixtures, PostgreSQL adapter checks, upload validation, and provider-service unit tests that mock Gemini. Live provider and database integration still require valid credentials and a reachable PostgreSQL instance.

## Storage and deployment notes

The JSON vector store remains available for local demos and tests. When `DATABASE_URL` is configured, the API selects the PostgreSQL/pgvector adapter, which stores chunk text, source metadata, and 1536-dimensional vectors in the database. During FastAPI startup, the service idempotently creates the pgvector extension, table, and indexes before accepting requests; no external SQL editor or public database access is required. The database role must have permission to create the extension and objects.

**Embedding model changes require a full re-embedding.** Vectors from different embedding models are not interchangeable, even when they have the same dimension. If the database already contains vectors created by another provider/model, remove those old indexed chunks and ingest them again after switching. Do not mix OpenAI and Gemini vectors in the same retrieval index.

On Render, set `DATABASE_URL` to the managed database's **Internal** connection string and add `GEMINI_API_KEY` in the service's Environment settings. Never commit API keys.

Gemini API free-tier quotas and model availability are controlled by Google and can change. Check the current Google AI Studio usage limits for the selected project. Do not send confidential or sensitive documents to a free-tier service unless its data-use terms are suitable for that content.

## Scope

This is an independently engineered portfolio project. Describe the hosted service as PostgreSQL-persistent and end-to-end verified only after successful live ingestion, retrieval, and a restart-persistence check against the configured managed database.
