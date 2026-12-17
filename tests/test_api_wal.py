"""Phase 2 task 8 - API writes to the WAL before store.enqueue.

Closes the durability gap: previously api.submit() only inserted into the
store, so a Postgres crash between "client got 202" and "row committed"
would silently lose the submission. Now the WAL append happens first, so
replay_into_store() can recover.

The WAL is optional: create_app(store) without wal_root keeps the old
behaviour (tests that don't care about durability).

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.store import InMemorySubmissionStore
from gapi.wal import list_pending_wal_files, read_wal_file, replay_into_store

pytestmark = pytest.mark.synthetic


def _payload(sid, qid="Q1", answer="a", student="STU"):
    return {
        "submission_id": sid,
        "student_id": student,
        "question_id": qid,
        "answer": answer,
    }


def _sub_dicts(subs):
    return [{
        "submission_id": s.submission_id,
        "student_id": s.student_id,
        "question_id": s.question_id,
        "answer": s.answer,
    } for s in subs]


# ---- no wal_root: old behaviour preserved ----

def test_app_without_wal_root_still_works():
    store = InMemorySubmissionStore()
    client = TestClient(create_app(store))
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    assert r.status_code == 202
    assert store.get_status("S1") == "pending"


# ---- with wal_root: writes WAL first ----

def test_app_with_wal_root_appends_to_wal(tmp_path):
    store = InMemorySubmissionStore()
    wal_root = tmp_path / "wal"
    client = TestClient(create_app(store, wal_root=wal_root))

    r = client.post("/v1/submissions", json={"submissions": [_payload("S1", answer="alpha")]})
    assert r.status_code == 202

    files = list_pending_wal_files(wal_root)
    assert len(files) == 1, f"expected 1 WAL file, got {files}"
    subs = read_wal_file(files[0])
    assert [s.submission_id for s in subs] == ["S1"]
    assert subs[0].answer == "alpha"


def test_app_with_wal_root_writes_every_submission_in_batch(tmp_path):
    store = InMemorySubmissionStore()
    wal_root = tmp_path / "wal"
    client = TestClient(create_app(store, wal_root=wal_root))

    batch = [_payload(f"S{i}") for i in range(1, 4)]
    client.post("/v1/submissions", json={"submissions": batch})

    files = list_pending_wal_files(wal_root)
    assert len(files) == 1
    subs = read_wal_file(files[0])
    assert sorted(s.submission_id for s in subs) == ["S1", "S2", "S3"]


def test_wal_written_even_for_duplicate_submission(tmp_path):
    """Duplicate detection is a store concern; the WAL sees every POST so
    replay can re-insert if the store lost the original."""
    store = InMemorySubmissionStore()
    wal_root = tmp_path / "wal"
    client = TestClient(create_app(store, wal_root=wal_root))

    client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    client.post("/v1/submissions", json={"submissions": [_payload("S1")]})

    files = list_pending_wal_files(wal_root)
    subs = read_wal_file(files[0])
    assert [s.submission_id for s in subs] == ["S1", "S1"]


# ---- recovery: WAL replays into a fresh store ----

def test_wal_survives_store_loss_and_replays(tmp_path):
    """Simulate: API accepted 3 submissions, store lost its rows (process
    restart with InMemorySubmissionStore), replay recovers all 3."""
    store1 = InMemorySubmissionStore()
    wal_root = tmp_path / "wal"
    client = TestClient(create_app(store1, wal_root=wal_root))

    client.post("/v1/submissions", json={"submissions": [
        _payload("S1"), _payload("S2"), _payload("S3"),
    ]})
    assert len(store1.pending()) == 3

    # "Process restart": new InMemorySubmissionStore, replay from WAL.
    store2 = InMemorySubmissionStore()
    n = replay_into_store(wal_root, store2)
    assert n == 3
    assert sorted(s.submission_id for s in store2.pending()) == ["S1", "S2", "S3"]


# ---- WAL order: WAL before store means a crash between them is recoverable ----

def test_wal_written_before_store_enqueue(tmp_path, monkeypatch):
    """If store.enqueue raises after the WAL write, the WAL file must still
    contain the submission ? that is the whole point of a write-ahead log."""
    store = InMemorySubmissionStore()
    wal_root = tmp_path / "wal"

    def explode(_sub):
        raise RuntimeError("simulated store crash")

    monkeypatch.setattr(store, "enqueue", explode)
    client = TestClient(create_app(store, wal_root=wal_root))

    with pytest.raises(RuntimeError, match="simulated store crash"):
        client.post("/v1/submissions", json={"submissions": [_payload("S1", answer="precious")]})

    files = list_pending_wal_files(wal_root)
    assert files, "WAL must have been written before store.enqueue raised"
    subs = read_wal_file(files[0])
    assert [s.submission_id for s in subs] == ["S1"]
    assert subs[0].answer == "precious"
