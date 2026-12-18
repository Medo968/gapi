"""H4 chunk 2 - WAL carries tenant_id/content_hash; replay uses enqueue_checked.
SYNTHETIC (rule 9).
"""
from __future__ import annotations

import json

import pytest

from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore, SqliteStore, apply_migrations
from gapi.tenants import content_hash
from gapi.wal import append_submission, replay_into_store

pytestmark = pytest.mark.synthetic


def _sub(sid, student="STU", qid="Q1", answer="a"):
    return Submission(submission_id=sid, student_id=student, question_id=qid, answer=answer)


def test_append_writes_tenant_fields(tmp_path):
    h = content_hash("STU", "Q1", "a")
    p = append_submission(tmp_path, _sub("acme/1001"), hour_bucket="2026121714",
                          tenant_id="acme", content_hash=h)
    row = json.loads(p.read_text("utf-8").strip())
    assert row["tenant_id"] == "acme"
    assert row["content_hash"] == h
    assert row["submission_id"] == "acme/1001"


def test_replay_keeps_tenant_and_hash_in_memory(tmp_path):
    h = content_hash("STU", "Q1", "a")
    append_submission(tmp_path, _sub("acme/1001"), hour_bucket="2026121714",
                      tenant_id="acme", content_hash=h)
    s = InMemorySubmissionStore()
    assert replay_into_store(tmp_path, s) == 1
    assert s._tenant["acme/1001"] == "acme"
    assert s._hash["acme/1001"] == h


def test_replay_keeps_tenant_and_hash_in_sqlite(tmp_path):
    h = content_hash("STU", "Q1", "a")
    append_submission(tmp_path, _sub("acme/1001"), hour_bucket="2026121714",
                      tenant_id="acme", content_hash=h)
    s = SqliteStore(":memory:")
    apply_migrations(s.conn)
    assert replay_into_store(tmp_path, s) == 1
    row = s.conn.execute("SELECT tenant_id, content_hash FROM submissions WHERE submission_id='acme/1001'").fetchone()
    assert row == ("acme", h)
    s.close()


def test_replay_conflict_not_accepted(tmp_path):
    h1 = content_hash("STU", "Q1", "a")
    h2 = content_hash("STU", "Q1", "different")
    append_submission(tmp_path, _sub("acme/1001"), hour_bucket="2026121714", tenant_id="acme", content_hash=h1)
    append_submission(tmp_path, _sub("acme/1001", answer="different"), hour_bucket="2026121714", tenant_id="acme", content_hash=h2)
    s = InMemorySubmissionStore()
    assert replay_into_store(tmp_path, s) == 1
    assert s._hash["acme/1001"] == h1


def test_old_wal_line_without_tenant_falls_back_to_enqueue(tmp_path):
    p = tmp_path / "wal-2026121714.jsonl"
    p.write_text(json.dumps({"submission_id": "S1", "student_id": "STU", "question_id": "Q1", "answer": "a"}) + "\n",
                 encoding="utf-8")
    s = InMemorySubmissionStore()
    assert replay_into_store(tmp_path, s) == 1
    assert s.get_status("S1") == "pending"