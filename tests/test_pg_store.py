"""Phase 2 task 16 - Postgres store.

PgStore implements SubmissionStore; PgCacheStore implements CacheStore; both
share the same psycopg connection. Real Postgres 17.

Run with:  pytest -m postgres
Requires:  $env:GAPI_TEST_PG_URL = "postgresql://postgres:<pw>@localhost:1411/gapi_test"
Without the env var, this whole module is skipped so the offline suite stays green.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import os

import pytest

from gapi.cache import CacheStore
from gapi.pg_store import PgCacheStore, PgStore, apply_pg_migrations
from gapi.schema import Grade, Submission
from gapi.store import SubmissionStore

if not os.environ.get("GAPI_TEST_PG_URL"):
    pytest.skip("GAPI_TEST_PG_URL not set; skipping Postgres tests", allow_module_level=True)

pytestmark = [pytest.mark.synthetic, pytest.mark.postgres]


def _sub(sid, qid="Q1", answer="a", student="STU"):
    return Submission(
        submission_id=sid, student_id=student, question_id=qid, answer=answer,
    )


def _grade(sid, item_ids=("R1",), status="auto", tier=2, flags=()):
    return Grade(
        submission_id=sid, item_ids=list(item_ids), score=1.0, max_score=1.5,
        reason="r", tier=tier, status=status, flags=list(flags),
        model="m", provider="p", prompt_version="p1", rubric_version="v1",
    )


@pytest.fixture
def pg_conn():
    import psycopg
    conn = psycopg.connect(os.environ["GAPI_TEST_PG_URL"], autocommit=False)
    apply_pg_migrations(conn)
    with conn.cursor() as cur:
        cur.execute("TRUNCATE cache_entries, grades, submissions RESTART IDENTITY")
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def pg_store(pg_conn):
    return PgStore(pg_conn)


@pytest.fixture
def pg_cache(pg_conn):
    return PgCacheStore(pg_conn)


# ---- protocol conformance ----

def test_pg_store_satisfies_protocol(pg_store):
    assert isinstance(pg_store, SubmissionStore)


def test_pg_cache_satisfies_protocol(pg_cache):
    assert isinstance(pg_cache, CacheStore)


def test_enqueue_idempotent(pg_store):
    assert pg_store.enqueue(_sub("S1")) is True
    assert pg_store.enqueue(_sub("S1")) is False
    assert len(pg_store.pending()) == 1


def test_pending_filtered_by_question(pg_store):
    pg_store.enqueue(_sub("S1", qid="QA"))
    pg_store.enqueue(_sub("S2", qid="QB"))
    pg_store.enqueue(_sub("S3", qid="QA"))
    assert [s.submission_id for s in pg_store.pending("QA")] == ["S1", "S3"]


def test_pending_with_limit(pg_store):
    for i in range(5):
        pg_store.enqueue(_sub(f"S{i}"))
    assert len(pg_store.pending(limit=3)) == 3


def test_pending_grouped(pg_store):
    pg_store.enqueue(_sub("S1", qid="QA"))
    pg_store.enqueue(_sub("S2", qid="QB"))
    pg_store.enqueue(_sub("S3", qid="QA"))
    grouped = pg_store.pending_grouped()
    assert set(grouped.keys()) == {"QA", "QB"}
    assert [s.submission_id for s in grouped["QA"]] == ["S1", "S3"]


def test_save_grade_and_get_grade_round_trip(pg_store):
    pg_store.enqueue(_sub("S1"))
    g = _grade("S1", item_ids=("R1", "R2"), flags=("retried",))
    pg_store.save_grade(g)
    got = pg_store.get_grade("S1")
    assert got is not None
    assert got.item_ids == ["R1", "R2"]
    assert got.score == 1.0
    assert got.max_score == 1.5
    assert got.tier == 2
    assert got.flags == ["retried"]
    assert got.model == "m"


def test_status_transitions(pg_store):
    pg_store.enqueue(_sub("S1"))
    assert pg_store.get_status("S1") == "pending"
    pg_store.save_grade(_grade("S1", status="review"))
    assert pg_store.get_status("S1") == "review"


def test_get_status_unknown(pg_store):
    assert pg_store.get_status("NOPE") is None


def test_get_grade_unknown(pg_store):
    assert pg_store.get_grade("NOPE") is None


def test_pending_excludes_graded(pg_store):
    pg_store.enqueue(_sub("S1"))
    pg_store.enqueue(_sub("S2"))
    pg_store.save_grade(_grade("S1"))
    assert [s.submission_id for s in pg_store.pending()] == ["S2"]


def test_ping(pg_store):
    assert pg_store.ping() is True


def test_apply_migrations_idempotent(pg_conn):
    apply_pg_migrations(pg_conn)


def test_bigserial_ids_increment(pg_store, pg_conn):
    pg_store.enqueue(_sub("S1"))
    pg_store.enqueue(_sub("S2"))
    with pg_conn.cursor() as cur:
        cur.execute("SELECT id, submission_id FROM submissions ORDER BY id")
        rows = cur.fetchall()
    assert rows[0][0] < rows[1][0]
    assert rows[0][1] == "S1"


def test_jsonb_round_trip(pg_store):
    pg_store.enqueue(_sub("S1"))
    g = _grade("S1", item_ids=("R1", "R2"), flags=("retried", "cache_hit"))
    pg_store.save_grade(g)
    got = pg_store.get_grade("S1")
    assert got.item_ids == ["R1", "R2"]
    assert got.flags == ["retried", "cache_hit"]


# ---- cache store ----

def test_cache_put_get_round_trip(pg_cache):
    g = _grade("S1", item_ids=("R1", "R2"))
    pg_cache.put("key-1", "hash-a", g)
    got = pg_cache.get("key-1", "hash-a")
    assert got is not None
    assert got.item_ids == ["R1", "R2"]


def test_cache_get_unknown(pg_cache):
    assert pg_cache.get("nope", "hash-a") is None


def test_cache_put_refuses_review(pg_cache):
    with pytest.raises(ValueError, match="review"):
        pg_cache.put("k", "h", _grade("S1", status="review"))


def test_cache_put_keeps_incumbent_on_collision(pg_cache):
    pg_cache.put("k", "hash-a", _grade("S1", item_ids=("R1",)))
    pg_cache.put("k", "hash-b", _grade("S1", item_ids=("R1", "R2")))
    got = pg_cache.get("k", "hash-a")
    assert got is not None
    assert got.item_ids == ["R1"]


def test_cache_persists_across_connections():
    import psycopg
    url = os.environ["GAPI_TEST_PG_URL"]
    conn1 = psycopg.connect(url, autocommit=False)
    apply_pg_migrations(conn1)
    with conn1.cursor() as cur:
        cur.execute("TRUNCATE cache_entries, grades, submissions RESTART IDENTITY")
    conn1.commit()
    PgCacheStore(conn1).put("key-p", "hash-p", _grade("S1", item_ids=("R1",)))
    conn1.close()

    conn2 = psycopg.connect(url, autocommit=False)
    try:
        got = PgCacheStore(conn2).get("key-p", "hash-p")
        assert got is not None
        assert got.item_ids == ["R1"]
    finally:
        conn2.close()


def test_cache_len(pg_cache):
    assert len(pg_cache) == 0
    pg_cache.put("k1", "h1", _grade("S1"))
    pg_cache.put("k2", "h2", _grade("S2"))
    assert len(pg_cache) == 2
