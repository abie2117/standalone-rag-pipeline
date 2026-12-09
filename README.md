# Standalone RAG Pipeline

A Python/FastAPI retrieval-augmented generation service with deterministic local feature-hash embeddings, PostgreSQL/pgvector persistence, hybrid retrieval, relevance filtering, and source citations. It supports both a no-key retrieval-only fallback and optional Groq-powered grounded answer generation.

## Live deployment

- **Live API:** https://standalone-rag-pipeline.onrender.com
- **Interactive API documentation:** https://standalone-rag-pipeline.onrender.com/docs
- **Source repository:** https://github.com/abie2117/standalone-rag-pipeline

The deployed service uses managed PostgreSQL with pgvector when DATABASE_URL is configured.

## Verified live behavior

The production deployment was manually evaluated through the live Swagger interface on December 9, 2026. The following question patterns passed:

| Evaluation | Observed result |
|---|---|
| Direct database question | Identified PostgreSQL with pgvector and returned citations |
| Vector dimension question | Identified 1,536 dimensions and returned citations |
| Hybrid retrieval question | Identified cosine similarity and PostgreSQL full-text search |
| Paraphrased retrieval question | Retrieved evidence for differently worded query and returned citations |
| Mixed supported/unsupported question | Answered the supported portion and omitted the unsupported developer identity |
| Multi-fact question | Answered both supported database and vector-dimension facts |
| Mixed multi-fact question | Answered both supported facts and omitted the unsupported developer identity |
| Unsupported-only question | Abstained with no citations and reason `model_insufficient_evidence` |

Across these checks, Groq generation was attempted, responses used `mode: "groq"`, and no provider fallback was reported. Supported answers contained inline citation markers that matched returned citation entries.

Earlier deployment checks also confirmed successful ingestion, retrieval, and persistence across a Render service restart. These are targeted manual checks, not a statistically representative benchmark. They do not establish universal answer accuracy, production-scale retrieval quality, or semantic understanding.

## Architecture

1. Accept text or supported document uploads (PDF, Markdown, TXT).
2. Extract text in memory and split it into overlapping chunks.
3. Generate deterministic 1,536-dimensional vectors locally using signed feature hashing over words and adjacent word pairs.
4. Store chunk text, source, and vectors in PostgreSQL/pgvector when DATABASE_URL is configured.
5. Rank candidates using cosine similarity plus PostgreSQL full-text ranking.
6. With GROQ_API_KEY configured, pass retrieved passages to Groq for a grounded natural-language answer with inline citations. Without the key, return retrieved passages and citations directly in retrieval_only mode.

## Answer-generation modes

### Retrieval-only fallback (no API key)

When GROQ_API_KEY is unset, POST /ask uses retrieval_only mode. It returns retrieved passages with source labels and relevance scores. This path needs no external AI credentials.

### Groq-powered generative mode

Set GROQ_API_KEY to enable grounded natural-language answer generation through Groq's OpenAI-compatible API (https://api.groq.com/openai/v1). GROQ_MODEL selects the model and defaults to openai/gpt-oss-20b. The generator receives only retrieved passages, is instructed to answer supported parts and abstain when evidence is insufficient, and returns claim-level citations. If the Groq request fails, the endpoint falls back to retrieval_only mode.

No retrieved passages results in abstained: true, regardless of whether Groq is configured.

### Partial answers and citation validation

The generator evaluates requested facts as separate claims. It can return supported claims while omitting unsupported parts of a mixed question. The application validates the response structure and citation indices, then adds inline citation markers. This provides structural citation validation; it does not independently prove that a cited passage semantically entails every claim.

### Response diagnostics

Every POST /ask response includes mode, generation_attempted, abstention_reason, and fallback_reason in addition to answer, citations, and abstained. The mode identifies the response path: groq or retrieval_only. generation_attempted is true only when a Groq request was actually attempted. abstention_reason is null unless the answer abstains; known reasons include no_relevant_passages and model_insufficient_evidence, as well as validation-related abstentions. fallback_reason identifies a provider fallback, such as groq_provider_error. These fields make abstentions and provider fallbacks diagnosable without exposing provider messages or credentials.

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

The vector dimension is fixed at 1,536 to match VECTOR(1536). Keep this dimension unchanged unless you deliberately migrate the schema and all stored vectors.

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

Set RAG_API_KEY to require an X-API-Key header on ingestion and question endpoints. Leave it unset for local development.

- Uploads are parsed in memory; arbitrary server filesystem paths are not accepted by the HTTP API.
- Only PDF, Markdown, and TXT extensions are accepted. Encrypted PDFs and non-UTF-8 text files are rejected.
- The API returns generic service errors rather than exposing internal exception details.

## Tests and retrieval evaluation

Run the automated tests and deterministic offline demo:

~~~bash
python -m pytest -q
python examples/run_offline_demo.py
~~~

Run the labeled retrieval-quality baseline:

~~~bash
python scripts/evaluate_retrieval.py
~~~

The evaluation runner embeds a small labeled corpus with the project's 1,536-dimensional EmbeddingService, queries an isolated temporary LocalVectorStore, and reports macro-averaged Precision@K, Recall@K, and Mean Reciprocal Rank (MRR). The default run uses K=3. A custom K or dataset can be supplied with `--k` and `--dataset`.

**Evaluation scope:** this is an offline local-store baseline, not a benchmark of the deployed PostgreSQL/pgvector adapter. Its six hand-labeled queries are a smoke-test dataset, not enough to make broad relevance claims. Expand and review the dataset using representative domain documents before comparing retrieval changes. The evaluation does not measure Groq answer quality. Production retrieval metrics require a separately isolated PostgreSQL-backed evaluation dataset and runner.

The test suite also covers local embedding determinism and dimensionality, PostgreSQL adapter contracts, upload validation, safe error logging, and answer-generation diagnostics. Live persistence requires a reachable PostgreSQL database.

## Deployment verification checklist

1. Confirm the Render service has DATABASE_URL configured with the database's Internal connection string.
2. Wait for the deployment to become Live.
3. Call POST /ingest and confirm chunks_indexed is greater than zero.
4. Call POST /ask and confirm it returns the ingested passage with a citation.
5. Restart or redeploy the service, then ask the same question again to confirm the passage remains in PostgreSQL.
6. For Groq mode, verify both a supported question and an unsupported-only question. Confirm citations for supported answers and abstention diagnostics for unsupported questions.

The production checks listed above were completed for the documented test cases. Do not generalize them into a claim of production-scale relevance or universal answer correctness.
