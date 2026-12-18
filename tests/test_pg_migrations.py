"""H3 - Postgres schema migrations. Assertions derive from pg_store.PG_MIGRATIONS.
Run: pytest -m postgres (needs GAPI_TEST_PG_URL); else the module is skipped.
SYNTHETIC (rule 9).
"""
from __future__ import annotations

import os

import pytest

from gapi import pg_store as pg_store_mod
from gapi.pg_store import apply_pg_migrations

if not os.environ.get("GAPI_TEST_PG_URL"):
    pytest.skip("GAPI_TEST_PG_URL not set; skipping Postgres migration tests", allow_module_level=True)

pytestmark = [pytest.mark.synthetic, pytest.mark.postgres]

LEGACY_DDL = (
    """
    CREATE TABLE IF NOT EXISTS submissions (
        id BIGSERIAL PRIMARY KEY,
        submission_id TEXT NOT NULL UNIQUE,
        student_id TEXT NOT NULL,
        question_id TEXT NOT NULL,
        answer TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        received_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_submissions_status ON submissions(status)",
    "CREATE INDEX IF NOT EXISTS idx_submissions_q_status ON submissions(question_id, status)",
    """
    CREATE TABLE IF NOT EXISTS grades (
        submission_id TEXT PRIMARY KEY,
        item_ids JSONB NOT NULL,
        score DOUBLE PRECISION NOT NULL,
        max_score DOUBLE PRECISION NOT NULL,
        reason TEXT NOT NULL,
        tier INTEGER NOT NULL,
        status TEXT NOT NULL,
        flags JSONB NOT NULL,
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        rubric_version TEXT NOT NULL,
        graded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cache_entries (
        key TEXT PRIMARY KEY,
        hash_form TEXT NOT NULL,
        grade_json JSONB NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
)


@pytest.fixture
def clean_conn():
    import psycopg
    conn = psycopg.connect(os.environ["GAPI_TEST_PG_URL"], autocommit=False)
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS schema_migrations, cache_entries, grades, submissions, tenants CASCADE")
    conn.commit()
    yield conn
    conn.close()


def _versions(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT version FROM schema_migrations")
        return {r[0] for r in cur.fetchall()}


def _expected():
    return {v for v, _ in pg_store_mod.PG_MIGRATIONS}


def test_fresh_db_records_version_1(clean_conn):
    apply_pg_migrations(clean_conn)
    assert 1 in _versions(clean_conn)
    assert _versions(clean_conn) == _expected()


def test_legacy_db_detected_and_recorded(clean_conn):
    with clean_conn.cursor() as cur:
        for stmt in LEGACY_DDL:
            cur.execute(stmt)
        cur.execute("INSERT INTO submissions (submission_id, student_id, question_id, answer) "
                    "VALUES ('S1', 'STU', 'Q1', 'a')")
    clean_conn.commit()
    apply_pg_migrations(clean_conn)
    assert _versions(clean_conn) == _expected()
    with clean_conn.cursor() as cur:
        cur.execute("SELECT submission_id, student_id, answer FROM submissions")
        assert cur.fetchall() == [("S1", "STU", "a")]


def test_second_run_is_noop(clean_conn):
    apply_pg_migrations(clean_conn)
    apply_pg_migrations(clean_conn)
    assert _versions(clean_conn) == _expected()


def test_failing_migration_rolls_back_and_does_not_record(clean_conn, monkeypatch):
    apply_pg_migrations(clean_conn)
    real = pg_store_mod.PG_MIGRATIONS
    expected = {v for v, _ in real}
    nxt = max(expected) + 1
    bad = (nxt, ("CREATE TABLE rollback_probe (x INTEGER)", "SELECT * FROM no_such_table_xyz"))
    monkeypatch.setattr(pg_store_mod, "PG_MIGRATIONS", real + (bad,))
    with pytest.raises(Exception):
        apply_pg_migrations(clean_conn)
    assert _versions(clean_conn) == expected
    with clean_conn.cursor() as cur:
        cur.execute("SELECT to_regclass('public.rollback_probe')")
        assert cur.fetchone()[0] is None