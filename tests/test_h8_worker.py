"""H8 worker: keyset pagination, GradeBuffer batching, transient retries/attempts,
paused tenants, pause file, single-worker lock (exit 6), idle-only loop sleep.

SYNTHETIC plumbing evidence only. Postgres lock variant needs GAPI_TEST_PG_URL.
"""

from __future__ import annotations

import os

import pytest

from gapi.llm import LLMError, MockClient
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore
from gapi import worker as worker_mod
from gapi.worker import GradeBuffer, WorkerLockLost, _reacquire_lock, loop, run_once

pytestmark = pytest.mark.synthetic


def _sub(sid, qid="Q1", answer=None):
    return Submission(submission_id=sid, student_id="STU", question_id=qid,
                      answer=answer if answer is not None else f"answer {sid}")


class _SpyStore(InMemorySubmissionStore):
    def __init__(self):
        super().__init__()
        self.save_calls = 0
        self.page_calls = []

    def save_grades(self, grades):
        self.save_calls += 1
        return super().save_grades(grades)

    def pending_page(self, question_id, *, limit, after_id=0, exclude_tenants=()):
        self.page_calls.append((question_id, limit, after_id))
        return super().pending_page(question_id, limit=limit, after_id=after_id,
                                    exclude_tenants=exclude_tenants)


def _client():
    return MockClient(mode="full")


def test_h8_pages_walk_every_pending_row_once(make_question):
    q = make_question("text", question_id="Q1")
    store = _SpyStore()
    for i in range(250):
        store.enqueue(_sub(f"S{i}"))
    stats = run_once(store, {"Q1": q}, lambda _q: _client(),
                     model="mock", provider="mock", worker_fetch=100)
    assert stats.graded == 250
    assert all(store.get_status(f"S{i}") == "auto" for i in range(250))
    q1_pages = [c for c in store.page_calls if c[0] == "Q1"]
    assert len(q1_pages) >= 3
    assert store.pending_page("Q1", limit=100, after_id=0) == []


def test_h8_unknown_question_rows_do_not_loop(make_question):
    q = make_question("text", question_id="Q1")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("KNOWN", qid="Q1"))
    store.enqueue(_sub("UNK", qid="NOPE"))
    stats = run_once(store, {"Q1": q}, lambda _q: _client(),
                     model="mock", provider="mock")
    assert stats.graded == 1
    assert store.get_status("KNOWN") == "auto"
    assert store.get_status("UNK") == "pending"


def test_h8_flush_every_batches_save_grades(make_question):
    q = make_question("text", question_id="Q1")
    store = _SpyStore()
    for i in range(1000):
        store.enqueue(_sub(f"S{i}"))
    stats = run_once(store, {"Q1": q}, lambda _q: _client(),
                     model="mock", provider="mock", flush_every=200)
    assert stats.graded == 1000
    assert store.save_calls <= 6, store.save_calls
    assert store.save_calls == 5


class _CrashClient:
    def __init__(self, crash_on_call):
        self._inner = MockClient(mode="full")
        self.calls = 0
        self.crash_on_call = crash_on_call

    def complete(self, prompt):
        self.calls += 1
        if self.calls == self.crash_on_call:
            raise RuntimeError("simulated crash")
        return self._inner.complete(prompt)


def test_h8_crash_midrun_flushed_graded_rest_pending(make_question):
    q = make_question("text", question_id="Q1")
    store = InMemorySubmissionStore()
    for i in range(40):
        store.enqueue(_sub(f"S{i}"))
    client = _CrashClient(crash_on_call=2)
    with pytest.raises(RuntimeError):
        run_once(store, {"Q1": q}, lambda _q: client,
                 model="mock", provider="mock", flush_every=7)
    graded = [i for i in range(40) if store.get_status(f"S{i}") == "auto"]
    pending = [i for i in range(40) if store.get_status(f"S{i}") == "pending"]
    assert len(graded) == 20 and len(pending) == 20


class _FailClient:
    def complete(self, prompt):
        raise LLMError("HTTP 500: provider down", status=500, attempts=1)


def test_h8_llm_error_retries_then_attempts_exhausted(make_question):
    q = make_question("text", question_id="Q1")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1"))
    for attempt in (1, 2):
        stats = run_once(store, {"Q1": q}, lambda _q: _FailClient(),
                         model="mock", provider="mock", max_attempts=3)
        assert store.get_status("S1") == "pending"
        assert store.get_attempts("S1") == attempt
        assert stats.graded == 0
    run_once(store, {"Q1": q}, lambda _q: _FailClient(),
             model="mock", provider="mock", max_attempts=3)
    assert store.get_status("S1") == "review"
    g = store.get_grade("S1")
    assert "attempts_exhausted" in g.flags and "llm_error" in g.flags


def test_h8_too_long_saved_immediately(make_question):
    q = make_question("text", question_id="Q1")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", answer="x" * 5000))
    run_once(store, {"Q1": q}, lambda _q: _client(),
             model="mock", provider="mock", max_answer_chars=10)
    g = store.get_grade("S1")
    assert g.status == "review" and "too_long" in g.flags


def test_h8_paused_tenant_rows_skipped(make_question):
    q = make_question("text", question_id="Q1")
    store = InMemorySubmissionStore()
    store.create_tenant("paused_t", "P", "k1", "x" * 32)
    store.set_tenant_paused("paused_t", True)
    store.enqueue_checked(_sub("PAUSED"), tenant_id="paused_t", content_hash="h")
    store.enqueue_checked(_sub("ACTIVE"), tenant_id="default", content_hash="h")
    stats = run_once(store, {"Q1": q}, lambda _q: _client(),
                     model="mock", provider="mock")
    assert store.get_status("PAUSED") == "pending"
    assert store.get_status("ACTIVE") == "auto"
    assert stats.graded == 1


def test_h8_pause_file_stops_dispatch(make_question, tmp_path):
    q = make_question("text", question_id="Q1")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1"))
    pause = tmp_path / "pause"
    pause.write_text("")
    stats = run_once(store, {"Q1": q}, lambda _q: _client(),
                     model="mock", provider="mock", pause_file=str(pause))
    assert stats.graded == 0
    assert store.get_status("S1") == "pending"


def test_h8_loop_sleeps_only_when_idle(make_question):
    q = make_question("text", question_id="Q1")
    store = InMemorySubmissionStore()
    sleeps = []
    loop(store, {"Q1": q}, lambda _q: _client(),
         model="mock", provider="mock", interval_s=30.0,
         sleep=sleeps.append, iterations=2)
    assert sleeps == [30.0]


def test_h8_reacquire_lock_raises_when_lost():
    class _Locked:
        def try_acquire_worker_lock(self):
            return False
    with pytest.raises(WorkerLockLost):
        _reacquire_lock(_Locked())


def test_h8_main_exits_6_when_lock_held(tmp_path, monkeypatch, make_question):
    qd = tmp_path / "qs"; qd.mkdir()
    q = make_question("text", question_id="Q1")
    (qd / "Q1.json").write_text(q.model_dump_json(), encoding="utf-8")
    class _LockedStore(InMemorySubmissionStore):
        def try_acquire_worker_lock(self):
            return False
    monkeypatch.setattr(worker_mod, "open_store", lambda _p: _LockedStore())
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: None)
    rc = worker_mod.main(["--once", "--questions", str(qd)],
                         env={"GAPI_STORE_PATH": str(tmp_path / "w.db"), "GAPI_PROVIDER": "mock"})
    assert rc == 6


def test_h8_main_exits_6_on_lock_lost(tmp_path, monkeypatch, make_question):
    qd = tmp_path / "qs"; qd.mkdir()
    q = make_question("text", question_id="Q1")
    (qd / "Q1.json").write_text(q.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: None)
    def raise_lost(*a, **kw):
        raise WorkerLockLost("lock lost")
    monkeypatch.setattr(worker_mod, "loop", raise_lost)
    rc = worker_mod.main(["--once", "--questions", str(qd)],
                         env={"GAPI_STORE_PATH": str(tmp_path / "w.db"), "GAPI_PROVIDER": "mock"})
    assert rc == 6


@pytest.mark.postgres
@pytest.mark.skipif(not os.environ.get("GAPI_TEST_PG_URL"), reason="needs GAPI_TEST_PG_URL")
def test_h8_pg_second_worker_lock_fails():
    import psycopg
    from gapi.pg_store import PgStore, apply_pg_migrations
    url = os.environ["GAPI_TEST_PG_URL"]
    c1 = psycopg.connect(url, autocommit=False)
    c2 = psycopg.connect(url, autocommit=False)
    try:
        apply_pg_migrations(c1)
        s1, s2 = PgStore(c1), PgStore(c2)
        assert s1.try_acquire_worker_lock() is True
        assert s2.try_acquire_worker_lock() is False
    finally:
        c1.close(); c2.close()