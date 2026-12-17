"""Phase 2 task 5 - persistent cache store.

SqliteCacheStore implements the CacheStore protocol from gapi/cache.py on top
of the same sqlite connection used by SqliteStore. Adds a cache_entries table
so cross-hour dedup works (InMemoryCache is lost on every restart).

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest

from gapi.cache import CacheStore, InMemoryCache
from gapi.cache_store import SqliteCacheStore
from gapi.schema import Grade
from gapi.store import SqliteStore, apply_migrations

pytestmark = pytest.mark.synthetic


def _grade(sid="S1", item_ids=("R1",), status="auto", tier=2, flags=()):
    return Grade(
        submission_id=sid, item_ids=list(item_ids), score=1.0, max_score=1.5,
        reason="r", tier=tier, status=status, flags=list(flags),
        model="m", provider="p", prompt_version="p1", rubric_version="v1",
    )


@pytest.fixture
def store_and_cache():
    s = SqliteStore(":memory:")
    apply_migrations(s.conn)
    c = SqliteCacheStore(s.conn)
    yield s, c
    s.close()


def test_in_memory_cache_satisfies_protocol():
    assert isinstance(InMemoryCache(), CacheStore)


def test_sqlite_cache_satisfies_protocol(store_and_cache):
    _, c = store_and_cache
    assert isinstance(c, CacheStore)


def test_put_then_get_round_trips(store_and_cache):
    _, c = store_and_cache
    g = _grade(item_ids=("R1", "R2"), flags=("retried",))
    c.put("key-1", "hash-a", g)
    got = c.get("key-1", "hash-a")
    assert got is not None
    assert got.item_ids == ["R1", "R2"]
    assert got.flags == ["retried"]
    assert got.score == 1.0


def test_get_unknown_returns_none(store_and_cache):
    _, c = store_and_cache
    assert c.get("no-such-key", "hash-a") is None


def test_put_rejects_review_grade(store_and_cache):
    _, c = store_and_cache
    with pytest.raises(ValueError, match="review"):
        c.put("key-1", "hash-a", _grade(status="review"))


def test_put_overwrites_existing_key(store_and_cache):
    _, c = store_and_cache
    c.put("key-1", "hash-a", _grade(item_ids=("R1",)))
    c.put("key-1", "hash-a", _grade(item_ids=("R1", "R2")))
    got = c.get("key-1", "hash-a")
    assert got.item_ids == ["R1", "R2"]


def test_cache_persists_across_sqlite_store_reopen(tmp_path):
    db = str(tmp_path / "gapi.db")
    s1 = SqliteStore(db)
    apply_migrations(s1.conn)
    c1 = SqliteCacheStore(s1.conn)
    c1.put("key-1", "hash-a", _grade(item_ids=("R1",)))
    s1.close()

    s2 = SqliteStore(db)
    c2 = SqliteCacheStore(s2.conn)
    got = c2.get("key-1", "hash-a")
    assert got is not None
    assert got.item_ids == ["R1"]
    s2.close()


def test_put_after_apply_migrations_is_idempotent(store_and_cache):
    s, c = store_and_cache
    apply_migrations(s.conn)
    apply_migrations(s.conn)
    c.put("k", "h", _grade())
    assert c.get("k", "h") is not None
