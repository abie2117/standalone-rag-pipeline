# Standalone RAG Pipeline

A Python/FastAPI retrieval-augmented generation service with deterministic local feature-hash embeddings, PostgreSQL/pgvector persistence, hybrid retrieval, relevance filtering, and source citations. It supports both a no-key retrieval-only fallback and optional Groq-powered grounded answer generation.

## Live deployment

- **Live API:** https://standalone-rag-pipeline.onrender.com
- **Interactive API documentation:** https://standalone-rag-pipeline.onrender.com/docs
- **Source repository:** https://github.com/abie2117/standalone-rag-pipeline

The deployed service uses managed PostgreSQL with pgvector when DATABASE_URL is configured.

## Verified live behavior

The production deployment completed the following end-to-end checks on December 4, 2026:

| Check | Observed result |
|---|---|
| Document ingestion (POST /ingest) | HTTP 200; one chunk indexed |
| Retrieval (POST /ask) | HTTP 200; relevant indexed passage returned |
| Retrieval mode | retrieval_only; no generative model configured |
| Citation | Source local-pgvector-test returned |
| Retrieval score in the verification query | 0.4495 |
| Persistence | The same passage and citation remained available after a Render service restart, without re-ingestion |
| External AI credentials | Not required for the verified local retrieval path |

The test passage described storing 1,536-dimensional vectors in PostgreSQL with pgvector and combining cosine similarity with PostgreSQL full-text search.

These checks verify the deployed ingestion, retrieval, citation, and restart-persistence path. They do not measure production-scale relevance or prove semantic understanding.

## Architecture

1. Accept text or supported document uploads (PDF, Markdown, TXT).
2. Extract text in memory and split it into overlapping chunks.
3. Generate deterministic 1536-dimensional vectors locally using signed feature hashing over words and adjacent word pairs.
4. Store chunk text, source, and vectors in PostgreSQL/pgvector when DATABASE_URL is configured.
5. Rank candidates using cosine similarity plus PostgreSQL full-text ranking.
6. With GROQ_API_KEY configured, pass the retrieved passages to Groq for a grounded natural-language answer with inline citations. Without the key, return the retrieved passages and citations directly in retrieval_only mode.

## Answer-generation modes

### Retrieval-only fallback (no API key)

When GROQ_API_KEY is unset, POST /ask automatically uses retrieval_only mode. It returns the retrieved passages with source labels and relevance scores. This path needs no external AI credentials and keeps the service usable when Groq is not configured.

### Groq-powered generative mode

Set GROQ_API_KEY to enable grounded natural-language answer generation through Groq's OpenAI-compatible API (https://api.groq.com/openai/v1). GROQ_MODEL selects the model and defaults to openai/gpt-oss-20b. The generator receives only the retrieved passages, is instructed to abstain when they do not sufficiently answer the question, and must return inline citations such as [1]. Responses with missing or invalid citations are rejected as abstentions. If the Groq request fails, the endpoint gracefully falls back to retrieval_only mode.

No retrieved passages always results in abstained: true, regardless of whether Groq is configured.

### Response diagnostics

Every POST /ask response includes mode, generation_attempted, abstention_reason, and fallback_reason in addition to answer, citations, and abstained. The mode identifies the response path: groq or retrieval_only. generation_attempted is true only when a Groq request was actually attempted. abstention_reason is null unless the answer abstains; known values include no_relevant_passages, model_insufficient_evidence, invalid_model_answer, missing_citations, invalid_citation_indices, and missing_or_invalid_inline_citations. fallback_reason identifies a provider fallback, such as groq_provider_error. This makes an empty-citation abstention diagnosable without exposing provider messages or credentials.

### Embedding limitation

Local feature hashing is deterministic and free to run, but it is **not a trained semantic embedding model**. It is a lightweight lexical baseline, not a substitute for a modern learned embedding model. PostgreSQL full-text ranking complements the local vectors for lexical matching. Groq adds answer generation; it does not change the existing local embedding or retrieval approach.

## Quick start

~~~bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
~~~

No API key is required for retrieval-only mode. Set GROQ_API_KEY in the environment to enable Groq-powered answer generation.

- GET / — health check
- POST /ingest — ingest a bounded text payload
- POST /ingest/file — upload a PDF, Markdown, or TXT file as multipart form data
- POST /ask — return grounded Groq-generated answers with inline citations when configured, otherwise retrieved passages and citations in retrieval_only mode

## PostgreSQL / pgvector

Set DATABASE_URL to the managed PostgreSQL Internal connection string on Render. When configured, the application selects the PostgreSQL adapter and initializes the pgvector extension, document_chunks table, and indexes at startup. The database role must be allowed to create the extension and objects.

The vector dimension is fixed at 1536 to match VECTOR(1536). Keep this dimension unchanged unless you deliberately migrate the schema and all stored vectors.

## Configuration

- DATABASE_URL (optional; when set, use PostgreSQL/pgvector).
- VECTOR_STORE_PATH (default: ./data/vectors.json; used only when DATABASE_URL is unset).
- SIMILARITY_THRESHOLD (default: 0.25).
- RAG_API_KEY (optional API-key protection).
- GROQ_API_KEY (optional; enables Groq-powered generative answers; unset uses retrieval_only mode).
- GROQ_MODEL (optional; defaults to openai/gpt-oss-20b).
- MAX_UPLOAD_BYTES (default: 10485760).
- MAX_TEXT_CHARACTERS (default: 100000).

## API protection and upload limits

Set RAG_API_KEY to require an X-API-Key header on both ingestion and question endpoints. Leave it unset for local development.

- Uploads are parsed in memory; arbitrary server filesystem paths are not accepted by the HTTP API.
- Only PDF, Markdown, and TXT extensions are accepted. Encrypted PDFs and non-UTF-8 text files are rejected.
- The API returns generic service errors rather than exposing internal exception details.

## Tests and evaluation

~~~bash
python -m pytest -q
python examples/run_offline_demo.py
~~~

The test suite includes local embedding determinism and dimensionality, retrieval evaluation, PostgreSQL adapter contracts, upload validation, safe error logging, and explicit answer-generation diagnostics. Live persistence requires a reachable PostgreSQL database.

## Deployment verification checklist

1. Confirm the Render service has DATABASE_URL configured with the database's Internal connection string.
2. Wait for the deployment to become Live.
3. Call POST /ingest and confirm chunks_indexed is greater than zero.
4. Call POST /ask and confirm it returns the ingested passage with a citation.
5. Restart or redeploy the service, then ask the same question again to confirm the passage remains in PostgreSQL.

The live deployment has completed these checks for the verification document described above. Do not generalize this single test into a claim of production-scale relevance or LLM-generated answers.
