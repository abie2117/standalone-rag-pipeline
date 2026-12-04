from app.retrieval import postgres_store


class FakeCursor:
    def __init__(self):
        self.executed = []
        self.rows = [("handbook.md", "Leave is approved by a manager.", 0.91)]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def executemany(self, sql, rows):
        self.executed.append((sql, list(rows)))

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, cursor):
        self.fake_cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        return self.fake_cursor


def test_postgres_store_inserts_text_source_and_vector(monkeypatch):
    cursor = FakeCursor()
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: FakeConnection(cursor))
    monkeypatch.setattr(postgres_store, "register_vector", lambda _connection: None)

    store = postgres_store.PostgresVectorStore("postgresql://example")
    store.add_documents([
        {"source": "handbook.md", "text": "Leave policy.", "embedding": [0.1, 0.2]}
    ])

    sql, rows = cursor.executed[0]
    assert "INSERT INTO document_chunks" in sql
    assert rows[0][0:2] == ("handbook.md", "Leave policy.")


def test_postgres_store_uses_hybrid_search_and_returns_sources(monkeypatch):
    cursor = FakeCursor()
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: FakeConnection(cursor))
    monkeypatch.setattr(postgres_store, "register_vector", lambda _connection: None)

    store = postgres_store.PostgresVectorStore("postgresql://example")
    results = store.similarity_search([0.1, 0.2], top_k=3, query_text="manager leave")

    sql, params = cursor.executed[0]
    assert "ts_rank_cd" in sql
    assert "embedding <=>" in sql
    assert params[1] == "manager leave"
    assert results == [
        {"source": "handbook.md", "text": "Leave is approved by a manager.", "score": 0.91}
    ]


def test_postgres_store_requires_database_url():
    try:
        postgres_store.PostgresVectorStore("")
    except ValueError as exc:
        assert "DATABASE_URL" in str(exc)
    else:
        raise AssertionError("Missing DATABASE_URL should be rejected")


def test_ensure_schema_creates_extension_and_tables_before_registering(monkeypatch):
    cursor = FakeCursor()
    connection = FakeConnection(cursor)
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)
    register_calls = []
    monkeypatch.setattr(
        postgres_store, "register_vector",
        lambda conn: register_calls.append(conn),
    )

    store = postgres_store.PostgresVectorStore("postgresql://example")
    store.ensure_schema()

    statements = [entry[0] for entry in cursor.executed]
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in sql for sql in statements)
    assert any("CREATE TABLE IF NOT EXISTS document_chunks" in sql for sql in statements)
    assert any("document_chunks_embedding_idx" in sql for sql in statements)
    assert register_calls == [connection]
