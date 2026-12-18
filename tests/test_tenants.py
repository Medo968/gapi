"""H4 chunk 1 - tenant helpers, content hashing, enqueue_checked, migration 2.
SYNTHETIC (rule 9).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from gapi import store as store_mod
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore, SqliteStore, apply_migrations
from gapi.tenants import (
    Tenant, TenantStore, content_hash, namespaced, split_namespaced, valid_tenant_id,
)

pytestmark = pytest.mark.synthetic


def _sub(sid, student="STU", qid="Q1", answer="a"):
    return Submission(submission_id=sid, student_id=student, question_id=qid, answer=answer)


def test_namespaced_roundtrip():
    assert namespaced("acme", "1001") == "acme/1001"
    assert split_namespaced("acme/1001") == ("acme", "1001")


def test_split_at_first_slash_only():
    assert split_namespaced("acme/a/b") == ("acme", "a/b")


def test_split_legacy_id_has_default_tenant():
    assert split_namespaced("S1") == ("default", "S1")


@pytest.mark.parametrize("tid", ["a", "acme", "a1", "a-b_c", "0", "a" * 32])
def test_valid_tenant_ids(tid):
    assert valid_tenant_id(tid)


@pytest.mark.parametrize("tid", ["", "A", "-a", "_a", "a/b", "a" * 33, "a b", "cafe-x" * 10])
def test_invalid_tenant_ids(tid):
    assert not valid_tenant_id(tid)


def test_content_hash_matches_sha256_of_json_array():
    expected = hashlib.sha256(json.dumps(["STU", "Q1", "a"], ensure_ascii=False).encode("utf-8")).hexdigest()
    assert content_hash("STU", "Q1", "a") == expected


def test_content_hash_changes_with_content():
    assert content_hash("STU", "Q1", "a") != content_hash("STU", "Q1", "b")
    assert content_hash("STU", "Q1", "a") != content_hash("OTHER", "Q1", "a")


def test_in_memory_enqueue_checked_accepted_duplicate_conflict():
    s = InMemorySubmissionStore()
    h1 = content_hash("STU", "Q1", "a")
    assert s.enqueue_checked(_sub("acme/1001"), tenant_id="acme", content_hash=h1) == "accepted"
    assert s.enqueue_checked(_sub("acme/1001"), tenant_id="acme", content_hash=h1) == "duplicate"
    h2 = content_hash("STU", "Q1", "different")
    assert s.enqueue_checked(_sub("acme/1001", answer="different"), tenant_id="acme", content_hash=h2) == "conflict"
    assert s.get_status("acme/1001") == "pending"


def test_in_memory_null_stored_hash_is_duplicate():
    s = InMemorySubmissionStore()
    assert s.enqueue(_sub("S1")) is True
    assert s.enqueue_checked(_sub("S1", answer="zzz"), tenant_id="default",
                             content_hash=content_hash("STU", "Q1", "zzz")) == "duplicate"


def test_two_tenants_same_client_id_both_stored():
    s = InMemorySubmissionStore()
    assert s.enqueue_checked(_sub("acme/1001", student="A"), tenant_id="acme",
                             content_hash=content_hash("A", "Q1", "a")) == "accepted"
    assert s.enqueue_checked(_sub("beta/1001", student="B"), tenant_id="beta",
                             content_hash=content_hash("B", "Q1", "b")) == "accepted"
    assert s.get_status("acme/1001") == "pending"
    assert s.get_status("beta/1001") == "pending"


def test_sqlite_enqueue_checked_accepted_duplicate_conflict():
    s = SqliteStore(":memory:")
    apply_migrations(s.conn)
    h1 = content_hash("STU", "Q1", "a")
    assert s.enqueue_checked(_sub("acme/1001"), tenant_id="acme", content_hash=h1) == "accepted"
    assert s.enqueue_checked(_sub("acme/1001"), tenant_id="acme", content_hash=h1) == "duplicate"
    h2 = content_hash("STU", "Q1", "different")
    assert s.enqueue_checked(_sub("acme/1001", answer="different"), tenant_id="acme", content_hash=h2) == "conflict"
    row = s.conn.execute("SELECT answer, tenant_id FROM submissions WHERE submission_id='acme/1001'").fetchone()
    assert row == ("a", "acme")
    s.close()


def test_migration_2_adds_tenant_columns_and_table():
    conn = sqlite3.connect(":memory:")
    apply_migrations(conn)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(submissions)")}
    assert {"tenant_id", "content_hash"} <= cols
    assert conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='tenants'").fetchone()
    assert {r[0] for r in conn.execute("SELECT version FROM schema_migrations")} == {v for v, _ in store_mod.MIGRATIONS}
    conn.close()


def test_migration_2_on_legacy_db_preserves_rows():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE submissions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                 "submission_id TEXT NOT NULL UNIQUE, student_id TEXT NOT NULL, question_id TEXT NOT NULL, "
                 "answer TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', "
                 "received_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    conn.execute("INSERT INTO submissions (submission_id, student_id, question_id, answer) VALUES ('S1','STU','Q1','a')")
    conn.commit()
    apply_migrations(conn)
    row = conn.execute("SELECT submission_id, tenant_id, content_hash, answer FROM submissions").fetchone()
    assert row == ("S1", "default", None, "a")
    conn.close()