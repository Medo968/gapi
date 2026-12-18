"""H3 - SQLite schema migrations. Assertions derive from store.MIGRATIONS so
later tasks that append migrations do not need to edit this file.
LEGACY_DDL is a literal copy of the Phase 2 schema. SYNTHETIC (rule 9).
"""
from __future__ import annotations

import sqlite3

import pytest

from gapi import store as store_mod
from gapi.store import apply_migrations

pytestmark = pytest.mark.synthetic

LEGACY_DDL = (
    """
    CREATE TABLE IF NOT EXISTS submissions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        submission_id TEXT NOT NULL UNIQUE,
        student_id TEXT NOT NULL,
        question_id TEXT NOT NULL,
        answer TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        received_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_submissions_status ON submissions(status)",
    "CREATE INDEX IF NOT EXISTS idx_submissions_q_status ON submissions(question_id, status)",
    """
    CREATE TABLE IF NOT EXISTS grades (
        submission_id TEXT PRIMARY KEY,
        item_ids TEXT NOT NULL,
        score REAL NOT NULL,
        max_score REAL NOT NULL,
        reason TEXT NOT NULL,
        tier INTEGER NOT NULL,
        status TEXT NOT NULL,
        flags TEXT NOT NULL,
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        rubric_version TEXT NOT NULL,
        graded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cache_entries (
        key TEXT PRIMARY KEY,
        hash_form TEXT NOT NULL,
        grade_json TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
)


def _versions(conn):
    return {r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}


def _tables(conn):
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}


def _expected():
    return {v for v, _ in store_mod.MIGRATIONS}


def test_fresh_db_records_version_1():
    conn = sqlite3.connect(":memory:")
    try:
        apply_migrations(conn)
        assert 1 in _versions(conn)
        assert _versions(conn) == _expected()
        assert {"submissions", "grades", "cache_entries", "schema_migrations"} <= _tables(conn)
        assert conn.execute("SELECT applied_at FROM schema_migrations WHERE version=1").fetchone()[0]
    finally:
        conn.close()


def test_legacy_db_detected_and_recorded_without_recreation():
    conn = sqlite3.connect(":memory:")
    try:
        for stmt in LEGACY_DDL:
            conn.execute(stmt)
        conn.execute("INSERT INTO submissions (submission_id, student_id, question_id, answer) "
                     "VALUES ('S1', 'STU', 'Q1', 'a')")
        conn.commit()
        assert "schema_migrations" not in _tables(conn)
        apply_migrations(conn)
        assert 1 in _versions(conn)
        assert _versions(conn) == _expected()
        assert conn.execute("SELECT submission_id, student_id, answer FROM submissions").fetchall() == [("S1", "STU", "a")]
    finally:
        conn.close()


def test_second_run_is_noop():
    conn = sqlite3.connect(":memory:")
    try:
        apply_migrations(conn)
        conn.execute("INSERT INTO submissions (submission_id, student_id, question_id, answer) "
                     "VALUES ('S1', 'STU', 'Q1', 'a')")
        conn.commit()
        apply_migrations(conn)
        assert _versions(conn) == _expected()
        assert conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0] == 1
    finally:
        conn.close()


def test_failing_migration_rolls_back_and_does_not_record(monkeypatch):
    conn = sqlite3.connect(":memory:")
    try:
        apply_migrations(conn)
        real = store_mod.MIGRATIONS
        expected = {v for v, _ in real}
        nxt = max(expected) + 1
        bad = (nxt, ("CREATE TABLE rollback_probe (x INTEGER)", "INSERT INTO no_such_table VALUES (1)"))
        monkeypatch.setattr(store_mod, "MIGRATIONS", real + (bad,))
        with pytest.raises(Exception):
            apply_migrations(conn)
        assert _versions(conn) == expected
        assert "rollback_probe" not in _tables(conn)
    finally:
        conn.close()