from __future__ import annotations

import os
import re
from contextlib import contextmanager
from uuid import uuid4

import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg import sql


def require_dedicated_database_url(env_name: str, required_marker: str) -> str:
    """Require an explicitly named, non-production evaluation/test database URL."""
    value = os.getenv(env_name, "").strip()
    if not value:
        raise RuntimeError(
            f"{env_name} is required; this operation never falls back to DATABASE_URL."
        )

    database_name = conninfo_to_dict(value).get("dbname", "")
    if not database_name or not re.search(required_marker, database_name, re.IGNORECASE):
        raise RuntimeError(
            f"{env_name} must point to a dedicated database whose name contains "
            f"{required_marker!r}; refusing to use an unmarked database."
        )
    return value


@contextmanager
def isolated_evaluation_schema(database_url: str, prefix: str):
    """Yield a connection URL scoped to a unique schema, then drop only that schema."""
    if not database_url:
        raise ValueError("An explicit dedicated evaluation/test database URL is required.")
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,20}", prefix):
        raise ValueError("Invalid evaluation schema prefix.")

    schema_name = f"{prefix}_{uuid4().hex}"
    with psycopg.connect(database_url) as connection:
        # Keep the shared pgvector extension in public, outside the disposable schema.
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        connection.execute(
            sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name))
        )

    scoped_url = make_conninfo(
        database_url, options=f"-c search_path={schema_name},public"
    )
    try:
        yield scoped_url
    finally:
        with psycopg.connect(database_url) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema_name)
                )
            )
