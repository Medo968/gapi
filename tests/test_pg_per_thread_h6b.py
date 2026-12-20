"""H6b - per-thread Postgres connections for the API.

One shared psycopg connection serialises ingest across request threads and is
not thread-safe. With per_thread=True, PgStore keeps one connection per thread
(lazily created from the saved DSN), tracks them all in a locked list, close()
closes all of them, and a closed connection is replaced on next use.
per_thread=False (the worker) keeps exactly one shared connection.

Every connection here is a fake injected via connect_fn: no Postgres needed.
SYNTHETIC plumbing evidence only.
"""

from __future__ import annotations

import threading

import pytest

from gapi.pg_store import PgStore
from gapi.store import SqliteStore, open_store

pytestmark = pytest.mark.synthetic

DSN = "postgresql://stub/gapi"


class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self._conn.executed.append(sql)

    def fetchall(self):
        return []

    def fetchone(self):
        return (None,)

    rowcount = 0


class _FakeConn:
    """Minimal psycopg-connection stand-in: closed flag, cursor, commit."""

    def __init__(self, dsn):
        self.dsn = dsn
        self.closed = False
        self.executed = []

    def cursor(self):
        if self.closed:
            raise RuntimeError("connection is closed")
        return _FakeCursor(self)

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        self.closed = True


class _Factory:
    """connect_fn stub that records every connection it creates."""

    def __init__(self):
        self.conns = []
        self._lock = threading.Lock()

    def __call__(self, dsn):
        conn = _FakeConn(dsn)
        with self._lock:
            self.conns.append(conn)
        return conn


def _in_thread(fn):
    out = {}

    def run():
        out["value"] = fn()

    t = threading.Thread(target=run)
    t.start()
    t.join(timeout=10)
    assert not t.is_alive(), "worker thread hung"
    return out["value"]


def test_h6b_two_threads_distinct_connections_reuse_within_thread():
    factory = _Factory()
    store = PgStore(None, dsn=DSN, per_thread=True, connect_fn=factory)
    try:
        def grab():
            first = store.conn
            assert store.ping() is True
            second = store.conn
            assert first is second, "connection not reused within one thread"
            return first

        ca = _in_thread(grab)
        cb = _in_thread(grab)
        assert ca is not cb, "two threads share one connection"
        main_conn = store.conn
        assert main_conn not in (ca, cb)
        assert len(factory.conns) == 3
    finally:
        store.close()


def test_h6b_close_closes_all_connections():
    factory = _Factory()
    store = PgStore(None, dsn=DSN, per_thread=True, connect_fn=factory)
    _in_thread(lambda: store.ping())
    _in_thread(lambda: store.ping())
    store.ping()  # main thread
    assert len(factory.conns) == 3
    store.close()
    assert all(c.closed for c in factory.conns)


def test_h6b_closed_connection_is_replaced_on_next_use():
    factory = _Factory()
    store = PgStore(None, dsn=DSN, per_thread=True, connect_fn=factory)
    try:
        first = store.conn
        first.close()
        second = store.conn
        assert second is not first
        assert not second.closed
        assert store.ping() is True
    finally:
        store.close()
    assert all(c.closed for c in factory.conns)


def test_h6b_per_thread_false_shares_one_connection():
    factory = _Factory()
    conn = factory(DSN)
    store = PgStore(conn, dsn=DSN, connect_fn=factory)
    try:
        assert store.conn is conn
        assert _in_thread(lambda: store.conn) is conn
        assert factory.conns == [conn], "connect_fn called for per_thread=False"
    finally:
        store.close()
    assert conn.closed


def test_h6b_initial_conn_belongs_to_constructing_thread():
    factory = _Factory()
    initial = factory(DSN)
    store = PgStore(initial, dsn=DSN, per_thread=True, connect_fn=factory)
    try:
        assert store.conn is initial
        other = _in_thread(lambda: store.conn)
        assert other is not initial
    finally:
        store.close()
    assert initial.closed and other.closed


def test_h6b_reconnect_replaces_only_calling_threads_connection():
    factory = _Factory()
    store = PgStore(None, dsn=DSN, per_thread=True, connect_fn=factory)
    try:
        got = {}
        ready = threading.Event()
        release = threading.Event()

        def worker():
            got["conn"] = store.conn
            ready.set()
            release.wait(10)
            got["after"] = store.conn

        t = threading.Thread(target=worker)
        t.start()
        assert ready.wait(10)
        mine = store.conn
        store.reconnect()
        assert store.conn is not mine
        assert mine.closed
        release.set()
        t.join(10)
        assert not t.is_alive()
        assert got["after"] is got["conn"], "other thread's connection was replaced"
        assert not got["conn"].closed
    finally:
        store.close()
    assert all(c.closed for c in factory.conns)


def test_h6b_open_store_per_thread_passes_connect_fn():
    factory = _Factory()
    store = open_store(DSN, per_thread=True, connect_fn=factory)
    try:
        assert isinstance(store, PgStore)
        a = _in_thread(lambda: store.conn)
        b = _in_thread(lambda: store.conn)
        assert a is not b
    finally:
        store.close()
    assert all(c.closed for c in factory.conns)


def test_h6b_open_store_default_per_thread_false():
    factory = _Factory()
    store = open_store(DSN, connect_fn=factory)
    try:
        assert isinstance(store, PgStore)
        initial = store.conn
        assert _in_thread(lambda: store.conn) is initial
        assert len(factory.conns) == 1
    finally:
        store.close()
    assert initial.closed


def test_h6b_open_store_sqlite_ignores_per_thread(tmp_path):
    store = open_store(str(tmp_path / "s.db"), per_thread=True)
    try:
        assert isinstance(store, SqliteStore)
    finally:
        store.close()