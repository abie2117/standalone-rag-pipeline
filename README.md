# Standalone RAG Pipeline

A Python/FastAPI retrieval-augmented generation service with deterministic local feature-hash embeddings, PostgreSQL/pgvector persistence, hybrid retrieval, relevance filtering, and source citations. The default live mode does not require an external AI API key.

## Architecture

1. Accept text or supported document uploads (PDF, Markdown, TXT).
2. Extract text in memory and split it into overlapping chunks.
3. Generate deterministic 1536-dimensional vectors locally using signed feature hashing over words and adjacent word pairs.
4. Store chunk text, source, and vectors in PostgreSQL/pgvector when `DATABASE_URL` is configured.
5. Rank candidates using cosine similarity plus PostgreSQL full-text ranking.
6. Return the best retrieved passages and source citations directly.

## Important: what local mode does and does not do

Local feature hashing is deterministic and free to run, but it is **not a trained semantic embedding model** and it does not generate natural-language answers. It is intended to verify ingestion, vector storage, retrieval, citations, and database persistence without external credentials. PostgreSQL full-text ranking complements the local vectors for lexical matching.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

No model API key is required.

- `GET /` — health check
- `POST /ingest` — ingest a bounded text payload
- `POST /ingest/file` — upload a PDF, Markdown, or TXT file as multipart form data
- `POST /ask` — return relevant stored passages and citations

## PostgreSQL / pgvector

Set `DATABASE_URL` to the managed PostgreSQL **Internal** connection string on Render. When configured, the application selects the PostgreSQL adapter and initializes the pgvector extension, `document_chunks` table, and indexes at startup. The database role must be allowed to create the extension and objects.

The vector dimension is fixed at 1536 to match `VECTOR(1536)`. Keep this dimension unchanged unless you deliberately migrate the schema and all stored vectors.

## Configuration

- `DATABASE_URL` (optional; when set, use PostgreSQL/pgvector).
- `VECTOR_STORE_PATH` (default: `./data/vectors.json`; used only when DATABASE_URL is unset).
- `SIMILARITY_THRESHOLD` (default: `0.25`).
- `RAG_API_KEY` (optional API-key protection).
- `MAX_UPLOAD_BYTES` (default: `10485760`).
- `MAX_TEXT_CHARACTERS` (default: `100000`).

## API protection and upload limits

Set `RAG_API_KEY` to require an `X-API-Key` header on both ingestion and question endpoints. Leave it unset for local development.

- Uploads are parsed in memory; arbitrary server filesystem paths are not accepted by the HTTP API.
- Only PDF, Markdown, and TXT extensions are accepted. Encrypted PDFs and non-UTF-8 text files are rejected.
- The API returns generic service errors rather than exposing internal exception details.

## Tests and evaluation

```bash
python -m pytest -q
python examples/run_offline_demo.py
```

The test suite includes local embedding determinism and dimensionality, retrieval evaluation, PostgreSQL adapter contracts, upload validation, and safe error logging. Live persistence still requires a reachable PostgreSQL database.

## Deployment verification checklist

1. Confirm the Render service has `DATABASE_URL` configured with the database's Internal connection string.
2. Wait for the deployment to become Live.
3. Call `POST /ingest` and confirm `chunks_indexed` is greater than zero.
4. Call `POST /ask` and confirm it returns the ingested passage with a citation.
5. Restart or redeploy the service, then ask the same question again to confirm the passage remains in PostgreSQL.

Do not describe the service as end-to-end verified until these live checks pass. This local retrieval mode intentionally does not claim LLM-generated answers.
