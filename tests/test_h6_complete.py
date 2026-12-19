"""H6a - batched WAL, batched store, API single-fsync ingest. SYNTHETIC."""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from gapi import wal as wal_mod
from gapi.api import create_app
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore, open_store

pytestmark = pytest.mark.synthetic


def _sub(sid, answer="a", qid="Q1"):
    return Submission(submission_id=sid, student_id="S", question_id=qid, answer=answer)


def _payload(n):
    return {"submissions": [
        {"submission_id": str(i), "student_id": f"S{i}", "question_id": "Q1", "answer": "a"}
        for i in range(n)
    ]}


def test_wal_append_submissions_one_fsync(tmp_path, monkeypatch):
    fsync_calls = [0]
    real_fsync = os.fsync
    def counting_fsync(fd):
        fsync_calls[0] += 1
        return real_fsync(fd)
    monkeypatch.setattr(os, "fsync", counting_fsync)

    items = [
        {"submission_id": str(i), "student_id": f"S{i}",
         "question_id": "Q1", "answer": "a", "tenant_id": "default", "content_hash": None}
        for i in range(10)
    ]
    wal_mod.append_submissions(str(tmp_path), items)
    assert fsync_calls[0] <= 2
    files = list(tmp_path.glob("*.jsonl"))
    assert files
    lines = files[0].read_text().strip().split("\n")
    assert len(lines) == 10


def test_api_batch_single_fsync_single_store_commit(tmp_path, monkeypatch):
    wal_root = tmp_path / "wal"
    wal_root.mkdir()
    store = InMemorySubmissionStore()

    fsync_calls = [0]
    real_fsync = os.fsync
    def counting_fsync(fd):
        fsync_calls[0] += 1
        return real_fsync(fd)
    monkeypatch.setattr(os, "fsync", counting_fsync)

    many_calls = [0]
    orig_many = store.enqueue_many_checked
    def spy_many(items, *a, **kw):
        many_calls[0] += 1
        return orig_many(items, *a, **kw)
    monkeypatch.setattr(store, "enqueue_many_checked", spy_many)

    c = TestClient(create_app(store, tenant_auth=False, wal_root=str(wal_root)))
    r = c.post("/v1/submissions", json=_payload(10))
    assert r.status_code == 202
    assert many_calls[0] == 1
    assert fsync_calls[0] <= 2


def test_store_failure_after_wal_returns_503(tmp_path, monkeypatch):
    wal_root = tmp_path / "wal"
    wal_root.mkdir()
    store = InMemorySubmissionStore()

    def boom(items, *a, **kw):
        raise RuntimeError("db down")
    monkeypatch.setattr(store, "enqueue_many_checked", boom)

    c = TestClient(create_app(store, tenant_auth=False, wal_root=str(wal_root)))
    r = c.post("/v1/submissions", json=_payload(3))
    assert r.status_code == 503
    assert r.headers.get("Retry-After") == "5"
    files = list(wal_root.glob("*.jsonl"))
    assert files, "WAL file should exist after failed store"


def test_store_failure_does_not_leak_internals(tmp_path, monkeypatch):
    wal_root = tmp_path / "wal"
    wal_root.mkdir()
    store = InMemorySubmissionStore()

    def boom(items, *a, **kw):
        raise RuntimeError("secret internal XYZ")
    monkeypatch.setattr(store, "enqueue_many_checked", boom)

    c = TestClient(create_app(store, tenant_auth=False, wal_root=str(wal_root)))
    r = c.post("/v1/submissions", json=_payload(1))
    assert r.status_code == 503
    assert "XYZ" not in r.text
    assert "Traceback" not in r.text


def test_enqueue_many_checked_accepts_all(tmp_path):
    s = open_store(str(tmp_path / "em.db"))
    s.create_tenant("t1", "T1", "gk_1", "s" * 64)
    items = [(_sub(str(i)), "t1", f"hash{i}") for i in range(10)]
    statuses = s.enqueue_many_checked(items)
    assert statuses == ["accepted"] * 10
    s.close()


def test_enqueue_many_checked_mixed_statuses(tmp_path):
    s = open_store(str(tmp_path / "mx.db"))
    s.create_tenant("t1", "T1", "gk_1", "s" * 64)
    s.enqueue_checked(_sub("1"), tenant_id="t1", content_hash="h1")
    items = [
        (_sub("1"), "t1", "h1"),
        (_sub("1"), "t1", "h1-other"),
        (_sub("2"), "t1", "h2"),
    ]
    statuses = s.enqueue_many_checked(items)
    assert statuses == ["duplicate", "conflict", "accepted"]
    s.close()


def test_enqueue_many_checked_inmemory():
    s = InMemorySubmissionStore()
    s.create_tenant("t1", "T1", "gk_1", "s" * 64)
    items = [(_sub(str(i)), "t1", f"hash{i}") for i in range(5)]
    statuses = s.enqueue_many_checked(items)
    assert statuses == ["accepted"] * 5