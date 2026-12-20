"""Phase 2 task 23 - PgStore reconnect + worker retry on OperationalError."""

from __future__ import annotations

import os

import pytest

from gapi.llm import LLMFatalError, MockClient
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore
from gapi.worker import main as worker_main, run_once

pytestmark = pytest.mark.synthetic


def _sub(sid, qid="Q1"):
    return Submission(
        submission_id=sid, student_id="STU", question_id=qid, answer="a",
    )


def _mock_factory():
    return lambda _q: MockClient(mode="full")


class _PingFalseStore(InMemorySubmissionStore):
    def __init__(self):
        super().__init__()
        self._ping = False
        self.reconnect_calls = 0
    def ping(self): return self._ping
    def reconnect(self):
        self.reconnect_calls += 1
        self._ping = True


class _FailOnceSaveStore(InMemorySubmissionStore):
    def __init__(self):
        super().__init__()
        self.save_calls = 0
        self.reconnect_calls = 0
        self._failed_once = False
    def ping(self): return True
    def reconnect(self): self.reconnect_calls += 1
    def save_grades(self, grades):
        self.save_calls += 1
        if not self._failed_once:
            self._failed_once = True
            import psycopg
            raise psycopg.OperationalError("simulated connection drop")
        super().save_grades(grades)


class _FailingSaveStore(InMemorySubmissionStore):
    def __init__(self):
        super().__init__()
        self.reconnect_calls = 0
    def ping(self): return True
    def reconnect(self): self.reconnect_calls += 1
    def save_grades(self, grades):
        raise RuntimeError("simulated non-operational error")


class _ReconnectFailsStore(InMemorySubmissionStore):
    def __init__(self):
        super().__init__()
        self.reconnect_calls = 0
    def ping(self): return False
    def reconnect(self):
        self.reconnect_calls += 1
        import psycopg
        raise psycopg.OperationalError("reconnect failed: server still down")


def test_run_once_reconnects_when_ping_fails(make_question):
    q = make_question("text")
    store = _PingFalseStore()
    store.enqueue(_sub("S1", qid=q.question_id))
    run_once(store, {q.question_id: q}, _mock_factory(),
             model="mock", provider="mock", batch_size=20)
    assert store.reconnect_calls == 1
    assert store.get_status("S1") == "auto"


def test_run_once_retries_once_on_operational_error(make_question):
    q = make_question("text")
    store = _FailOnceSaveStore()
    store.enqueue(_sub("S1", qid=q.question_id))
    store.enqueue(_sub("S2", qid=q.question_id))
    run_once(store, {q.question_id: q}, _mock_factory(),
             model="mock", provider="mock", batch_size=20)
    assert store.reconnect_calls == 1
    assert store.get_status("S1") == "auto"
    assert store.get_status("S2") == "auto"


def test_run_once_does_not_retry_non_operational(make_question):
    q = make_question("text")
    store = _FailingSaveStore()
    store.enqueue(_sub("S1", qid=q.question_id))
    with pytest.raises(RuntimeError, match="simulated non-operational error"):
        run_once(store, {q.question_id: q}, _mock_factory(),
                 model="mock", provider="mock", batch_size=20)
    assert store.reconnect_calls == 0


def test_run_once_propagates_if_reconnect_fails(make_question):
    q = make_question("text")
    store = _ReconnectFailsStore()
    store.enqueue(_sub("S1", qid=q.question_id))
    import psycopg
    with pytest.raises(psycopg.OperationalError, match="reconnect failed"):
        run_once(store, {q.question_id: q}, _mock_factory(),
                 model="mock", provider="mock", batch_size=20)
    assert store.reconnect_calls == 1


def test_worker_main_returns_4_on_storage_error(monkeypatch, tmp_path, make_question):
    import gapi.worker as worker_mod
    qdir = tmp_path / "qs"
    qdir.mkdir()
    q = make_question("text", question_id="Q1")
    (qdir / "Q1.json").write_text(q.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: None)
    def raising_loop(*a, **kw):
        import psycopg
        raise psycopg.OperationalError("simulated storage failure")
    monkeypatch.setattr(worker_mod, "loop", raising_loop)
    rc = worker_main(
        argv=["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "g.db"), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 4


def test_worker_main_still_returns_3_on_llm_fatal(monkeypatch, tmp_path, make_question):
    import gapi.worker as worker_mod
    qdir = tmp_path / "qs"
    qdir.mkdir()
    q = make_question("text", question_id="Q1")
    (qdir / "Q1.json").write_text(q.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: None)
    def raising_loop(*a, **kw):
        raise LLMFatalError("HTTP 401", status=401, attempts=1)
    monkeypatch.setattr(worker_mod, "loop", raising_loop)
    rc = worker_main(
        argv=["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "g.db"), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 3


@pytest.mark.postgres
@pytest.mark.skipif(not os.environ.get("GAPI_TEST_PG_URL"),
                    reason="needs GAPI_TEST_PG_URL")
def test_pg_store_reconnect_opens_fresh_connection():
    import psycopg
    from gapi.pg_store import PgStore
    url = os.environ["GAPI_TEST_PG_URL"]
    conn = psycopg.connect(url, autocommit=False)
    s = PgStore(conn, dsn=url)
    old_conn = s.conn
    s.reconnect()
    try:
        assert s.conn is not old_conn
        assert s.ping() is True
    finally:
        s.close()


@pytest.mark.postgres
@pytest.mark.skipif(not os.environ.get("GAPI_TEST_PG_URL"),
                    reason="needs GAPI_TEST_PG_URL")
def test_open_store_passes_dsn_to_pgstore():
    from gapi.store import open_store
    url = os.environ["GAPI_TEST_PG_URL"]
    s = open_store(url)
    try:
        assert s._dsn == url
    finally:
        s.close()
