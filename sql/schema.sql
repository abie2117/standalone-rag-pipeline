CREATE EXTENSION IF NOT EXISTS vector;

-- Embeddings from text-embedding-3-small use 1536 dimensions by default.
-- Keep this column dimension aligned with the configured embedding model.
CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(1536) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx
ON document_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE INDEX IF NOT EXISTS document_chunks_content_fts_idx
ON document_chunks USING GIN (to_tsvector('simple', content));
