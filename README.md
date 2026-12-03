# Standalone RAG Pipeline

A Python retrieval-augmented generation service demonstrating document ingestion, chunking, embeddings, semantic retrieval, relevance filtering, grounded answers, and source citations.

## Architecture

1. Load PDF, Markdown, and text documents.
2. Split documents into overlapping chunks while retaining source metadata.
3. Create OpenAI embeddings.
4. Retrieve the most relevant chunks using cosine similarity.
5. Apply a relevance threshold before generation.
6. Generate an answer grounded in retrieved context and return source references; abstain when context is insufficient.

The starter includes a local JSON vector store for development and a PostgreSQL/pgvector schema for a database-backed deployment.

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

- `GET /` — service status
- `POST /ingest` — ingest a local document path
- `POST /ask` — ask a question against the indexed content

## Storage and production notes

The JSON store is intended for local demonstration only; it is not safe for concurrent multi-worker writes. The supplied pgvector schema uses 1536 dimensions for `text-embedding-3-small`. Configure the database adapter and dimension consistently before deployment. The demo API accepts local paths and should be replaced with controlled uploads and validation in production.

This starter uses OpenAI embeddings and chat. Azure OpenAI can be added by configuring the SDK with the deployment-specific endpoint and API version.

## Tests

```bash
pytest
```

## Scope

This is an independently engineered portfolio project, not a claim of production deployment. Evaluate retrieval quality, citation correctness, and abstention behavior with a representative document set before production use.
