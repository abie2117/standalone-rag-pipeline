import os
from collections.abc import Sequence

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector


class PostgresVectorStore:
    """PostgreSQL/pgvector store with semantic and PostgreSQL full-text ranking.

    Apply sql/schema.sql to the target database before enabling DATABASE_URL.
    The database role needs permission to use the vector extension and table.
    """

    def __init__(self, database_url: str | None = None):
        self.database_url = database_url or os.getenv("DATABASE_URL", "")
        if not self.database_url:
            raise ValueError("DATABASE_URL is required for PostgreSQL storage.")

    def _connect(self):
        connection = psycopg.connect(self.database_url)
        register_vector(connection)
        return connection

    def add_documents(self, documents: Sequence[dict]) -> None:
        if not documents:
            return
        rows = [
            (item["source"], item["text"], Vector(item["embedding"]))
            for item in documents
        ]
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO document_chunks (source, content, embedding)
                    VALUES (%s, %s, %s)
                    """,
                    rows,
                )

    def similarity_search(
        self, query_embedding: list[float], top_k: int = 5, query_text: str | None = None
    ) -> list[dict]:
        query_vector = Vector(query_embedding)
        if query_text and query_text.strip():
            sql = """
                WITH ranked AS (
                    SELECT
                        source,
                        content AS text,
                        1 - (embedding <=> %s) AS cosine_similarity,
                        ts_rank_cd(
                            to_tsvector('simple', content),
                            plainto_tsquery('simple', %s)
                        ) AS lexical_score
                    FROM document_chunks
                )
                SELECT
                    source,
                    text,
                    (0.75 * ((cosine_similarity + 1) / 2.0)
                     + 0.25 * lexical_score) AS score
                FROM ranked
                ORDER BY score DESC
                LIMIT %s
            """
            params = (query_vector, query_text, top_k)
        else:
            sql = """
                SELECT
                    source,
                    content AS text,
                    (1 - (embedding <=> %s)) AS cosine_similarity,
                    ((1 - (embedding <=> %s)) + 1) / 2.0 AS score
                FROM document_chunks
                ORDER BY embedding <=> %s
                LIMIT %s
            """
            params = (query_vector, query_vector, query_vector, top_k)

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(sql, params)
                rows = cursor.fetchall()

        return [
            {"source": row[0], "text": row[1], "score": float(row[-1])}
            for row in rows
        ]
