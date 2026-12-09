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

Run the unit tests and deterministic offline demo:

~~~bash
python -m pytest -q
python examples/run_offline_demo.py
~~~

### Shared labeled dataset

Both retrieval backends are evaluated against the exact same fixture:

- Dataset: `tests/fixtures/postgres_retrieval_quality.json`
- 24 synthetic policy and operations passages.
- 72 manually labeled queries: 60 single-passage queries and 12 multi-passage queries with two relevant sources each.
- Related distractor passages cover adjacent topics so lexical overlap alone is not always sufficient.
- Query wording includes direct terms, paraphrases, and multi-part questions.

The fixture is a small, human-labeled engineering baseline. Review labels and expand it with representative, non-sensitive documents before drawing broad conclusions. It is not a customer-data benchmark.

### Local and PostgreSQL evaluations

Run the local JSON-backed baseline:

~~~bash
python scripts/evaluate_retrieval.py
~~~

Run the real PostgreSQL/pgvector evaluation:

~~~bash
python scripts/evaluate_postgres_retrieval.py
~~~

Both commands default to the shared 24-document/72-query fixture and K=3. Both use the same 1,536-dimensional `EmbeddingService`, hybrid retrieval interface, and metric implementation. Each reports macro-averaged:

- **Precision@3:** relevant result slots divided by three.
- **Recall@3:** fraction of all labeled relevant sources retrieved in the top three.
- **MRR:** reciprocal rank of the first relevant source, averaged over queries.
- **Hit Rate@3:** fraction of queries with at least one relevant source in the top three.

Each report also includes per-query relevant and retrieved sources, making misses inspectable. Compare the local and PostgreSQL reports side by side; do not treat either result as Groq answer quality.

### Dedicated database safety

The PostgreSQL evaluation and integration tests **never read or fall back to `DATABASE_URL`**.

- `scripts/evaluate_postgres_retrieval.py` requires `RAG_EVAL_DATABASE_URL`.
- `tests/test_postgres_integration.py` requires `TEST_DATABASE_URL` at test collection time. Missing or invalid configuration fails immediately; integration tests do not silently skip.
- Both URLs must point to a dedicated database whose database name contains `eval` or `test`.
- Each run creates a uniquely named temporary schema, sets its connection search path to that schema, and drops only that schema when finished. It does not truncate or drop existing tables or the database.
- Never point either variable at the Render production database.

For a local disposable PostgreSQL instance with pgvector, start the official pgvector image:

~~~bash
docker run --name rag-eval-pg \
  -e POSTGRES_DB=rag_eval_test \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 -d pgvector/pgvector:pg16
~~~

Set the two dedicated variables to that disposable database before running tests and the PostgreSQL evaluator:

~~~bash
export TEST_DATABASE_URL='postgresql://postgres:postgres@localhost:5432/rag_eval_test'
export RAG_EVAL_DATABASE_URL='postgresql://postgres:postgres@localhost:5432/rag_eval_test'
python -m pytest
python scripts/evaluate_retrieval.py
python scripts/evaluate_postgres_retrieval.py
~~~

The GitHub Actions workflow starts its own disposable `pgvector/pgvector:pg16` service, sets both dedicated variables, and runs mandatory PostgreSQL integration tests plus both evaluations. CI therefore does not depend on Render or any production credentials.

The mocked tests in `tests/test_postgres_store.py` remain useful for checking SQL contracts. The real integration tests additionally exercise extension/schema setup, 1,536-dimensional vector storage, hybrid search, empty results, and the complete shared evaluation dataset against PostgreSQL/pgvector.

## Deployment verification checklist

1. Confirm the Render service has DATABASE_URL configured with the database's Internal connection string.
2. Wait for the deployment to become Live.
3. Call POST /ingest and confirm chunks_indexed is greater than zero.
4. Call POST /ask and confirm it returns the ingested passage with a citation.
5. Restart or redeploy the service, then ask the same question again to confirm the passage remains in PostgreSQL.
6. For Groq mode, verify both a supported question and an unsupported-only question. Confirm citations for supported answers and abstention diagnostics for unsupported questions.

The production checks listed above were completed for the documented test cases. Do not generalize them into a claim of production-scale relevance or universal answer correctness.
