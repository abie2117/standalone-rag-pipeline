# Standalone RAG Pipeline

A Python/FastAPI retrieval-augmented generation service demonstrating document ingestion, chunking, OpenAI embeddings, hybrid retrieval, relevance filtering, grounded answers, citations, and abstention.

## Architecture

1. Accept text or supported document uploads (PDF, Markdown, TXT).
2. Extract text in memory and split it into overlapping chunks.
3. Create OpenAI embeddings.
4. Rank candidates with a weighted combination of cosine similarity and lexical term overlap.
5. Apply a configurable relevance threshold before generation.
6. Generate an answer grounded in retrieved context and return source references; abstain when no context passes the threshold.

## Quick start: offline demo (no API key)

The deterministic offline walkthrough demonstrates section ingestion, feature-hash embeddings, hybrid semantic/lexical ranking, citations, and abstention without calling an LLM or external API:

```bash
python examples/run_offline_demo.py
```

**Important:** offline answers are deterministic demonstration fixtures, not LLM-generated responses. Feature-hash embeddings are for reproducibility and education, not a substitute for a trained embedding model or a production retrieval benchmark.

## Live API setup

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. Never commit secrets.

Start the API:

```bash
uvicorn app.main:app --reload
```

- `GET /` — health check
- `POST /ingest` — ingest a bounded text payload
- `POST /ingest/file` — upload a PDF, Markdown, or TXT file as multipart form data
- `POST /ask` — ask a question against indexed content

Text ingestion example:

```bash
curl -X POST http://localhost:8000/ingest \\
  -H "Content-Type: application/json" \\
  -d '{"text":"Refunds are processed within 5 business days.","source":"policy.md"}'
```

File upload example:

```bash
curl -X POST http://localhost:8000/ingest/file \\
  -F "file=@sample_docs/employee-handbook.md"
```

Question example:

```bash
curl -X POST http://localhost:8000/ask \\
  -H "Content-Type: application/json" \\
  -d '{"question":"How long do refunds take?"}'
```

## API protection and upload limits

Set `RAG_API_KEY` to require an `X-API-Key` header on both ingestion and question endpoints. Leave it unset for local development. On Render, add it as a secret environment variable in the service settings; do not put the value in source control.

- `MAX_UPLOAD_BYTES` defaults to 10 MiB.
- `MAX_TEXT_CHARACTERS` defaults to 100,000 characters.
- Uploads are parsed in memory; arbitrary server filesystem paths are not accepted by the HTTP API.
- Only PDF, Markdown, and TXT extensions are accepted. Encrypted PDFs and non-UTF-8 text files are rejected.
- The API returns generic service errors rather than exposing internal exception details.

## Configuration

- `OPENAI_API_KEY`
- `OPENAI_CHAT_MODEL` (default: `gpt-4o-mini`)
- `OPENAI_EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- `DATABASE_URL` (optional; when set, use PostgreSQL/pgvector)
- `VECTOR_STORE_PATH` (default: `./data/vectors.json`; used only when DATABASE_URL is unset)
- `SIMILARITY_THRESHOLD` (default: `0.25`)
- `RAG_API_KEY` (optional API-key protection)
- `MAX_UPLOAD_BYTES` (default: `10485760`)
- `MAX_TEXT_CHARACTERS` (default: `100000`)

## Tests and evaluation

```bash
python -m pytest -q
```

The suite includes deterministic retrieval fixtures, abstention checks, and upload validation. The retrieval fixture is a smoke test, not a representative benchmark; expand it with domain documents, hard negatives, paraphrases, and independently reviewed relevance labels before drawing conclusions about real-world retrieval quality.

GitHub Actions runs the test suite and deterministic offline demo on pushes and pull requests.

## Storage and deployment limitations

The JSON vector store remains available for local demos and tests. When `DATABASE_URL` is configured, the API selects the PostgreSQL/pgvector adapter, which stores chunk text, source metadata, and vectors in the database and ranks results using cosine similarity plus PostgreSQL full-text search. During FastAPI startup, the service idempotently creates the pgvector extension, table, and indexes before accepting requests; no external SQL editor or public database access is required. The database role must have permission to create the extension and objects. The schema currently fixes vectors at 1536 dimensions for `text-embedding-3-small`; if you change embedding models or dimensions, update the schema and recreate/reindex vectors accordingly. On Render, set `DATABASE_URL` to the managed database's **Internal** connection string in the service's Environment settings. Until that is configured and the live service is verified against it, the hosted service must still be described as using its configured JSON store.

Azure OpenAI is not currently wired as a provider.

## Scope

This is an independently engineered portfolio project. The live API uses configured OpenAI models; the offline walkthrough is a deterministic simulation. Do not describe the hosted service as database-persistent until a managed PostgreSQL database is connected and the live service has been verified using it.
