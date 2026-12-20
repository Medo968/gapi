"""Phase 2 task 17 - store factory + entry point wiring.

open_store(url_or_path) dispatches SQLite vs Postgres by URL scheme.
open_cache(store) dispatches CacheStore by store type.

Before this task: api.__main__ and worker.main both constructed SqliteStore
directly; worker's default-cache resolver used hasattr(store, "conn") which
returned SqliteCacheStore for a PgStore (would crash).

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import os

import pytest

from gapi.schema import Submission
from gapi.store import (
    InMemorySubmissionStore,
    SqliteStore,
    open_cache,
    open_store,
)

pytestmark = pytest.mark.synthetic

pg_skip = pytest.mark.skipif(
    not os.environ.get('GAPI_TEST_PG_URL'),
    reason='needs GAPI_TEST_PG_URL',
)


def _sub(sid, qid="Q1", answer="a", student="STU"):
    return Submission(
        submission_id=sid, student_id=student, question_id=qid, answer=answer,
    )


# ---- open_store ----

def test_open_store_sqlite_path(tmp_path):
    s = open_store(str(tmp_path / "g.db"))
    try:
        assert isinstance(s, SqliteStore)
        row = s.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='submissions'"
        ).fetchone()
        assert row is not None, "migrations not applied by open_store"
    finally:
        s.close()


def test_open_store_sqlite_round_trip(tmp_path):
    s = open_store(str(tmp_path / "g.db"))
    try:
        assert s.enqueue(_sub("S1")) is True
        assert s.get_status("S1") == "pending"
    finally:
        s.close()


# ---- open_cache ----

def test_open_cache_for_sqlite_store(tmp_path):
    from gapi.cache_store import SqliteCacheStore
    s = open_store(str(tmp_path / "g.db"))
    try:
        c = open_cache(s)
        assert isinstance(c, SqliteCacheStore)
    finally:
        s.close()


def test_open_cache_for_in_memory_store():
    from gapi.cache import InMemoryCache
    c = open_cache(InMemorySubmissionStore())
    assert isinstance(c, InMemoryCache)


# ---- PgStore.close() ----

@pytest.mark.postgres
@pg_skip
def test_pg_store_close_closes_connection():
    import psycopg
    from gapi.pg_store import PgStore
    conn = psycopg.connect(os.environ["GAPI_TEST_PG_URL"], autocommit=False)
    s = PgStore(conn)
    s.close()
    assert s.ping() is False


# ---- API main uses open_store ----

def test_build_app_calls_open_store(monkeypatch, tmp_path):
    from gapi.api import __main__ as api_main
    from gapi.config import Settings

    fake = InMemorySubmissionStore()
    calls = []
    def fake_open(path, *, per_thread=False):
        calls.append((path, per_thread))
        return fake
    monkeypatch.setattr(api_main, "open_store", fake_open)

    settings = Settings.from_env({"GAPI_STORE_PATH": str(tmp_path / "x.db")})
    app = api_main.build_app(settings)
    try:
        assert calls == [(str(tmp_path / "x.db"), True)]
        assert app.state.store is fake
    finally:
        fake.close()


# ---- worker main uses open_store ----

def test_worker_main_calls_open_store(monkeypatch, tmp_path, make_question):
    import gapi.worker as worker_mod

    qdir = tmp_path / "qs"
    qdir.mkdir()
    q = make_question("text", question_id="Q1")
    (qdir / "Q1.json").write_text(q.model_dump_json(), encoding="utf-8")

    fake = InMemorySubmissionStore()
    calls = []
    def fake_open(path):
        calls.append(path)
        return fake
    monkeypatch.setattr(worker_mod, "open_store", fake_open)
    monkeypatch.setattr(worker_mod, "loop", lambda *a, **kw: None)
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: None)

    rc = worker_mod.main(
        argv=["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": "some-path", "GAPI_PROVIDER": "mock"},
    )
    assert rc == 0
    assert calls == ["some-path"]
    fake.close()


# ---- worker default cache dispatch ----

@pytest.mark.postgres
@pg_skip
def test_worker_run_once_uses_pg_cache_for_pg_store(monkeypatch, tmp_path, make_question):
    """The old hasattr(conn) heuristic returned SqliteCacheStore for PgStore."""
    import psycopg
    from gapi.cache_store import SqliteCacheStore
    from gapi.pg_store import PgCacheStore, PgStore
    from gapi.worker import run_once

    q = make_question("text", question_id="Q1")
    conn = psycopg.connect(os.environ["GAPI_TEST_PG_URL"], autocommit=False)
    try:
        from gapi.pg_store import apply_pg_migrations
        apply_pg_migrations(conn)
        with conn.cursor() as cur:
            cur.execute("TRUNCATE cache_entries, grades, submissions RESTART IDENTITY")
        conn.commit()

        # run_once() returns early when nothing is pending ? the open_cache spy
        # is only reached once there is at least one submission to grade.
        PgStore(conn).enqueue(_sub("S1", qid="Q1"))

        import gapi.worker as worker_mod
        captured = {}
        original = worker_mod.open_cache
        def spy_cache(store):
            c = original(store)
            captured["cache_type"] = type(c)
            return c
        monkeypatch.setattr(worker_mod, "open_cache", spy_cache)

        store = PgStore(conn)
        from gapi.worker import build_client
        from gapi.config import Settings
        settings = Settings.from_env({"GAPI_PROVIDER": "mock"})
        client = build_client(settings)

        run_once(store, {"Q1": q}, lambda _q: client,
                 model="mock", provider="mock", batch_size=20)

        assert "cache_type" in captured, "run_once did not call open_cache"
        assert captured["cache_type"] is PgCacheStore, (
            f"expected PgCacheStore, got {captured['cache_type'].__name__}"
        )
    finally:
        conn.close()
