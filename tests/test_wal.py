"""Phase 2 task 4 - local WAL + object storage adapter.

Durability layer: on ingest, append raw answers to a local JSONL file per
UTC hour, fsync, and a sidecar uploads closed (previous-hour) files to object
storage. On restart, replay unuploaded WAL files into the store.

Two modules:
  gapi/wal.py      append_submission, read_wal_file, list_pending_wal_files,
                   replay_into_store
  gapi/storage.py  StorageBackend protocol, MemoryStorage, upload_closed_files

Everything is offline: WAL writes to tmp_path, storage is MemoryStorage.
SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import json

import pytest

from gapi.schema import Submission
from gapi.storage import MemoryStorage, StorageBackend, upload_closed_files
from gapi.store import InMemorySubmissionStore
from gapi.wal import (
    append_submission,
    list_pending_wal_files,
    read_wal_file,
    replay_into_store,
)

pytestmark = pytest.mark.synthetic


def _sub(sid, qid="Q1", answer="a", student="S"):
    return Submission(
        submission_id=sid, student_id=student, question_id=qid, answer=answer,
    )


# ---- WAL append / read ----

def test_append_creates_hour_file(tmp_path):
    p = append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")
    assert p.exists()
    assert p.name == "wal-2026121714.jsonl"
    lines = p.read_text("utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["submission_id"] == "S1"
    assert row["answer"] == "a"


def test_append_same_hour_accumulates(tmp_path):
    append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")
    append_submission(tmp_path, _sub("S2"), hour_bucket="2026121714")
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    assert len(files[0].read_text("utf-8").strip().splitlines()) == 2


def test_append_different_hours_different_files(tmp_path):
    append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")
    append_submission(tmp_path, _sub("S2"), hour_bucket="2026121715")
    files = sorted(p.name for p in tmp_path.glob("*.jsonl"))
    assert files == ["wal-2026121714.jsonl", "wal-2026121715.jsonl"]


def test_read_wal_roundtrip(tmp_path):
    append_submission(tmp_path, _sub("S1", answer="alpha"), hour_bucket="2026121714")
    append_submission(tmp_path, _sub("S2", answer="beta"), hour_bucket="2026121714")
    path = next(tmp_path.glob("*.jsonl"))
    subs = read_wal_file(path)
    assert [s.submission_id for s in subs] == ["S1", "S2"]
    assert subs[0].answer == "alpha"
    assert subs[1].answer == "beta"


def test_list_pending_ignores_uploaded(tmp_path):
    p = append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")
    assert len(list_pending_wal_files(tmp_path)) == 1
    p.rename(p.with_name(p.name + ".uploaded"))
    assert len(list_pending_wal_files(tmp_path)) == 0


# ---- Uploader ----

def test_memory_storage_satisfies_protocol():
    assert isinstance(MemoryStorage(), StorageBackend)


def test_upload_skips_current_hour(tmp_path):
    append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")  # past
    append_submission(tmp_path, _sub("S2"), hour_bucket="2026121715")  # current
    backend = MemoryStorage()
    uploaded = upload_closed_files(tmp_path, backend, now_bucket="2026121715")
    assert len(uploaded) == 1
    assert "wal-2026121714" in uploaded[0]
    # Current-hour file still on disk, not renamed
    assert (tmp_path / "wal-2026121715.jsonl").exists()
    assert not (tmp_path / "wal-2026121715.jsonl.uploaded").exists()


def test_upload_marks_files_uploaded(tmp_path):
    append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")
    backend = MemoryStorage()
    uploaded = upload_closed_files(tmp_path, backend, now_bucket="2026121715")
    assert len(uploaded) == 1
    assert (tmp_path / "wal-2026121714.jsonl.uploaded").exists()
    assert not (tmp_path / "wal-2026121714.jsonl").exists()
    key = uploaded[0]
    assert backend.exists(key)
    assert b"S1" in backend.download(key)


def test_upload_is_idempotent(tmp_path):
    append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")
    backend = MemoryStorage()
    upload_closed_files(tmp_path, backend, now_bucket="2026121715")
    second = upload_closed_files(tmp_path, backend, now_bucket="2026121715")
    assert second == []


# ---- Replay into store ----

def test_replay_enqueues_into_store(tmp_path):
    append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")
    append_submission(tmp_path, _sub("S2"), hour_bucket="2026121714")
    store = InMemorySubmissionStore()
    n = replay_into_store(tmp_path, store)
    assert n == 2
    assert store.get_status("S1") == "pending"
    assert store.get_status("S2") == "pending"


def test_replay_is_idempotent(tmp_path):
    append_submission(tmp_path, _sub("S1"), hour_bucket="2026121714")
    store = InMemorySubmissionStore()
    first = replay_into_store(tmp_path, store)
    second = replay_into_store(tmp_path, store)
    assert first == 1
    assert second == 0
    assert len(store.pending()) == 1
