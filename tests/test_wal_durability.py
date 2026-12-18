"""Phase 2 task 18 - WAL durability: FileStorage backend, upload loop, startup replay.

FileStorage writes uploads to a local directory (durable across process
restarts) using temp-file + os.replace so a crash mid-write never leaves a
half-written object that looks complete. The upload loop periodically calls
wal.upload_closed_files to move closed-hour WAL files to the backend.
Startup replay reads any WAL files that were never uploaded (i.e. the API
crashed before the uploader ran) and pushes them back into the store.

StorageBackend is a strict 4-method protocol: put, get, list, exists.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import os

import pytest

from gapi.schema import Submission
from gapi.storage import (
    FileStorage,
    MemoryStorage,
    StorageBackend,
    upload_closed_files,
)
from gapi.store import InMemorySubmissionStore
from gapi.wal import (
    append_submission,
    replay_on_startup,
    upload_loop,
)

pytestmark = pytest.mark.synthetic


def _sub(sid, qid="Q1", answer="a", student="STU"):
    return Submission(
        submission_id=sid, student_id=student, question_id=qid, answer=answer,
    )


# ---- StorageBackend strict protocol ----

def test_memory_storage_satisfies_strict_protocol():
    s = MemoryStorage()
    for method in ("put", "get", "list", "exists"):
        assert hasattr(s, method), f"MemoryStorage missing {method!r}"


def test_memory_storage_get_round_trip():
    s = MemoryStorage()
    s.put("k1", b"hello")
    assert s.get("k1") == b"hello"


def test_memory_storage_get_missing_raises():
    with pytest.raises(KeyError):
        MemoryStorage().get("nope")


def test_memory_storage_list_all():
    s = MemoryStorage()
    s.put("a/one", b"1")
    s.put("a/two", b"2")
    s.put("b/three", b"3")
    assert s.list() == ["a/one", "a/two", "b/three"]


def test_memory_storage_list_prefix():
    s = MemoryStorage()
    s.put("a/one", b"1")
    s.put("a/two", b"2")
    s.put("b/three", b"3")
    assert s.list(prefix="a/") == ["a/one", "a/two"]
    assert s.list(prefix="z/") == []


# ---- FileStorage ----

def test_file_storage_satisfies_strict_protocol(tmp_path):
    s = FileStorage(tmp_path)
    assert isinstance(s, StorageBackend)
    for method in ("put", "get", "list", "exists"):
        assert hasattr(s, method)


def test_file_storage_put_get_exists(tmp_path):
    s = FileStorage(tmp_path)
    assert s.exists("a/b/c") is False
    s.put("a/b/c", b"hello")
    assert s.exists("a/b/c") is True
    assert s.get("a/b/c") == b"hello"


def test_file_storage_persists_across_instances(tmp_path):
    FileStorage(tmp_path).put("k1", b"data")
    s2 = FileStorage(tmp_path)
    assert s2.exists("k1") is True
    assert s2.get("k1") == b"data"


def test_file_storage_put_overwrites(tmp_path):
    s = FileStorage(tmp_path)
    s.put("k1", b"old")
    s.put("k1", b"new")
    assert s.get("k1") == b"new"


def test_file_storage_put_creates_nested_dirs(tmp_path):
    s = FileStorage(tmp_path)
    s.put("2026/12/18/wal-file.jsonl", b"x")
    assert (tmp_path / "2026" / "12" / "18" / "wal-file.jsonl").exists()


def test_file_storage_accepts_str_root(tmp_path):
    s = FileStorage(str(tmp_path))
    s.put("k", b"v")
    assert s.exists("k")


def test_file_storage_get_missing_raises(tmp_path):
    with pytest.raises(KeyError):
        FileStorage(tmp_path).get("nope")


def test_file_storage_list_all(tmp_path):
    s = FileStorage(tmp_path)
    s.put("a/one", b"1")
    s.put("a/two", b"2")
    s.put("b/three", b"3")
    assert s.list() == ["a/one", "a/two", "b/three"]


def test_file_storage_list_prefix(tmp_path):
    s = FileStorage(tmp_path)
    s.put("a/one", b"1")
    s.put("b/three", b"3")
    assert s.list(prefix="a/") == ["a/one"]


def test_file_storage_list_ignores_tmp_files(tmp_path):
    s = FileStorage(tmp_path)
    s.put("k1", b"v1")
    (tmp_path / "k2.tmp").write_bytes(b"partial")
    assert s.list() == ["k1"]


def test_file_storage_put_is_atomic(tmp_path, monkeypatch):
    s = FileStorage(tmp_path)
    s.put("k", b"good")
    def boom(*a, **kw):
        raise RuntimeError("simulated crash before rename")
    monkeypatch.setattr("gapi.storage.os.replace", boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        s.put("k", b"bad")
    assert s.get("k") == b"good"


def test_file_storage_put_failure_leaves_no_partial_for_new_key(tmp_path, monkeypatch):
    s = FileStorage(tmp_path)
    def boom(*a, **kw):
        raise RuntimeError("simulated crash before rename")
    monkeypatch.setattr("gapi.storage.os.replace", boom)
    with pytest.raises(RuntimeError):
        s.put("fresh", b"v")
    assert s.exists("fresh") is False


# ---- upload_loop ----

def test_upload_loop_uploads_closed_files(tmp_path):
    wal_root = tmp_path / "wal"
    backend = FileStorage(tmp_path / "backend")
    append_submission(wal_root, _sub("S1"), hour_bucket="2026121810")
    append_submission(wal_root, _sub("S2"), hour_bucket="2026121810")
    sleeps = []
    upload_loop(
        wal_root, backend,
        interval_s=60,
        now_bucket_fn=lambda: "2026121811",
        sleep=lambda s: sleeps.append(s),
        iterations=1,
    )
    assert len(sleeps) == 0
    assert backend.exists("wal-2026121810.jsonl")
    assert b"S1" in backend.get("wal-2026121810.jsonl")
    assert (wal_root / "wal-2026121810.jsonl.uploaded").exists()


def test_upload_loop_skips_current_hour(tmp_path):
    wal_root = tmp_path / "wal"
    backend = FileStorage(tmp_path / "backend")
    append_submission(wal_root, _sub("S1"), hour_bucket="2026121810")
    append_submission(wal_root, _sub("S2"), hour_bucket="2026121811")
    upload_loop(
        wal_root, backend,
        interval_s=60,
        now_bucket_fn=lambda: "2026121811",
        sleep=lambda _: None,
        iterations=1,
    )
    assert backend.exists("wal-2026121810.jsonl")
    assert not backend.exists("wal-2026121811.jsonl")
    assert (wal_root / "wal-2026121811.jsonl").exists()


def test_upload_loop_sleeps_between_iterations(tmp_path):
    wal_root = tmp_path / "wal"
    backend = MemoryStorage()
    sleeps = []
    upload_loop(
        wal_root, backend,
        interval_s=30,
        now_bucket_fn=lambda: "2026121811",
        sleep=lambda s: sleeps.append(s),
        iterations=3,
    )
    assert sleeps == [30, 30]


def test_upload_loop_survives_upload_errors(tmp_path):
    wal_root = tmp_path / "wal"
    append_submission(wal_root, _sub("S1"), hour_bucket="2026121810")

    class FailingBackend:
        def put(self, key, data):
            raise RuntimeError("simulated upload failure")
        def get(self, key):
            raise KeyError(key)
        def exists(self, key):
            return False
        def list(self, prefix=""):
            return []

    upload_loop(
        wal_root, FailingBackend(),
        interval_s=60,
        now_bucket_fn=lambda: "2026121811",
        sleep=lambda _: None,
        iterations=2,
    )
    assert (wal_root / "wal-2026121810.jsonl").exists()
    assert not (wal_root / "wal-2026121810.jsonl.uploaded").exists()


# ---- replay_on_startup ----

def test_replay_on_startup_enqueues_unuploaded(tmp_path):
    wal_root = tmp_path / "wal"
    append_submission(wal_root, _sub("S1"), hour_bucket="2026121810")
    append_submission(wal_root, _sub("S2"), hour_bucket="2026121810")
    store = InMemorySubmissionStore()
    n = replay_on_startup(wal_root, store)
    assert n == 2
    assert store.get_status("S1") == "pending"


def test_replay_on_startup_is_idempotent(tmp_path):
    wal_root = tmp_path / "wal"
    append_submission(wal_root, _sub("S1"), hour_bucket="2026121810")
    store = InMemorySubmissionStore()
    first = replay_on_startup(wal_root, store)
    second = replay_on_startup(wal_root, store)
    assert first == 1
    assert second == 0


def test_replay_on_startup_ignores_uploaded_files(tmp_path):
    wal_root = tmp_path / "wal"
    p = append_submission(wal_root, _sub("S1"), hour_bucket="2026121810")
    p.rename(p.with_name(p.name + ".uploaded"))
    store = InMemorySubmissionStore()
    assert replay_on_startup(wal_root, store) == 0


def test_replay_on_startup_no_wal_root_is_noop():
    store = InMemorySubmissionStore()
    assert replay_on_startup(None, store) == 0


# ---- build_app calls replay_on_startup ----

def test_build_app_replays_wal_on_startup(monkeypatch, tmp_path):
    from gapi.api import __main__ as api_main
    from gapi.config import Settings
    wal_root = tmp_path / "wal"
    wal_root.mkdir()
    append_submission(wal_root, _sub("S1"), hour_bucket="2026121810")
    calls = []
    def spy(wal_root_arg, store):
        calls.append(wal_root_arg)
        return 0
    import gapi.api.__main__ as mod
    monkeypatch.setattr(mod, "replay_on_startup", spy, raising=False)
    settings = Settings.from_env({
        "GAPI_STORE_PATH": str(tmp_path / "g.db"),
        "GAPI_WAL_ROOT": str(wal_root),
    })
    app = api_main.build_app(settings)
    try:
        assert calls == [str(wal_root)]
    finally:
        app.state.store.close()


def test_build_app_does_not_call_replay_without_wal_root(monkeypatch, tmp_path):
    from gapi.api import __main__ as api_main
    from gapi.config import Settings
    calls = []
    import gapi.api.__main__ as mod
    monkeypatch.setattr(
        mod, "replay_on_startup",
        lambda wr, s: calls.append(wr) or 0,
        raising=False,
    )
    settings = Settings.from_env({"GAPI_STORE_PATH": str(tmp_path / "g.db")})
    app = api_main.build_app(settings)
    try:
        assert calls == []
    finally:
        app.state.store.close()
