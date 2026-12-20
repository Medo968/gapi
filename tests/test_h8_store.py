"""H8 store layer: attempts migration, keyset pending_page, batched save_grades,
bump_attempts, paused_tenants, single-worker lock, cache put_many.

SYNTHETIC plumbing evidence only. Postgres variants need GAPI_TEST_PG_URL.
"""

from __future__ import annotations

import os

import pytest

from gapi.cache_store import SqliteCacheStore
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore, open_store

pytestmark = pytest.mark.synthetic

pg_skip = pytest.mark.skipif(not os.environ.get("GAPI_TEST_PG_URL"),
                             reason="needs GAPI_TEST_PG_URL")


def _sub(sid, qid="Q1", answer="a"):
    return Submission(submission_id=sid, student_id="STU", question_id=qid, answer=answer)


def _sqlite(tmp_path):
    return open_store(str(tmp_path / "h8.db"))


# ---- migration: attempts column ----

def test_h8_attempts_column_default_zero(tmp_path):
    s = _sqlite(tmp_path)
    try:
        s.enqueue(_sub("S1"))
        assert s.get_attempts("S1") == 0
        cols = {r[1] for r in s.conn.execute("PRAGMA table_info(submissions)").fetchall()}
        assert "attempts" in cols
    finally:
        s.close()


# ---- pending_page ----

def _exercise_pending_page(s):
    for i in range(5):
        s.enqueue(_sub(f"S{i}", qid="Q1"))
    s.enqueue(_sub("OTHER", qid="Q2"))
    page1 = s.pending_page("Q1", limit=2, after_id=0)
    assert [sub.submission_id for _, sub in page1] == ["S0", "S1"]
    assert all(isinstance(rid, int) for rid, _ in page1)
    last = page1[-1][0]
    page2 = s.pending_page("Q1", limit=2, after_id=last)
    assert [sub.submission_id for _, sub in page2] == ["S2", "S3"]
    assert page2[0][0] > last
    page3 = s.pending_page("Q1", limit=2, after_id=page2[-1][0])
    assert [sub.submission_id for _, sub in page3] == ["S4"]
    assert s.pending_page("Q1", limit=2, after_id=page3[-1][0]) == []
    assert s.pending_page("Q2", limit=10, after_id=0)[0][1].submission_id == "OTHER"


def test_h8_pending_page_sqlite(tmp_path):
    s = _sqlite(tmp_path)
    try:
        _exercise_pending_page(s)
    finally:
        s.close()


def test_h8_pending_page_in_memory():
    _exercise_pending_page(InMemorySubmissionStore())


def _exercise_exclude(s):
    s.create_tenant("t1", "T1", "k1", "x" * 32)
    s.create_tenant("t2", "T2", "k2", "y" * 32)
    s.enqueue_checked(_sub("A"), tenant_id="t1", content_hash="h")
    s.enqueue_checked(_sub("B"), tenant_id="t2", content_hash="h")
    s.set_tenant_paused("t1", True)
    assert s.paused_tenants() == ["t1"]
    page = s.pending_page("Q1", limit=10, after_id=0, exclude_tenants=s.paused_tenants())
    assert [sub.submission_id for _, sub in page] == ["B"]


def test_h8_exclude_paused_sqlite(tmp_path):
    s = _sqlite(tmp_path)
    try:
        _exercise_exclude(s)
    finally:
        s.close()


def test_h8_exclude_paused_in_memory():
    _exercise_exclude(InMemorySubmissionStore())


# ---- save_grades + bump_attempts + lock ----

def _exercise_writes(s, make_grade):
    s.enqueue(_sub("S1"))
    s.enqueue(_sub("S2"))
    g1 = make_grade(submission_id="S1", status="auto")
    g2 = make_grade(submission_id="S2", status="review")
    s.save_grades([g1, g2])
    assert s.get_status("S1") == "auto"
    assert s.get_status("S2") == "review"
    assert s.get_grade("S1").submission_id == "S1"
    assert s.bump_attempts(["S1"]) == {"S1": 1}
    assert s.bump_attempts(["S1", "S2"]) == {"S1": 2, "S2": 1}
    assert s.get_attempts("S1") == 2
    assert s.try_acquire_worker_lock() is True


def test_h8_writes_sqlite(tmp_path, make_grade):
    s = _sqlite(tmp_path)
    try:
        _exercise_writes(s, make_grade)
    finally:
        s.close()


def test_h8_writes_in_memory(make_grade):
    _exercise_writes(InMemorySubmissionStore(), make_grade)


# ---- cache put_many ----

def test_h8_put_many_sqlite(tmp_path, make_grade):
    s = _sqlite(tmp_path)
    try:
        cache = SqliteCacheStore(s.conn)
        g1 = make_grade(submission_id="S1", status="auto")
        g2 = make_grade(submission_id="S2", status="auto")
        cache.put_many([("k1", "h1", g1), ("k2", "h2", g2)])
        assert len(cache) == 2
        assert cache.get("k1", "h1").submission_id == "S1"
        # incumbent kept on hash collision
        cache.put_many([("k1", "OTHER", make_grade(submission_id="X", status="auto"))])
        assert cache.get("k1", "h1").submission_id == "S1"
        # review refused
        with pytest.raises(ValueError):
            cache.put_many([("k3", "h3", make_grade(submission_id="S3", status="review"))])
    finally:
        s.close()


# ---- Postgres variants ----

@pytest.mark.postgres
@pg_skip
def test_h8_pg_store_layer(make_grade):
    from gapi.pg_store import PgCacheStore
    url = os.environ["GAPI_TEST_PG_URL"]
    s = open_store(url)
    try:
        with s.conn.cursor() as cur:
            cur.execute("TRUNCATE submissions, grades, cache_entries, tenants RESTART IDENTITY CASCADE")
        s.conn.commit()
        def _clean():
            with s.conn.cursor() as cur:
                cur.execute("TRUNCATE submissions, grades, cache_entries, tenants RESTART IDENTITY CASCADE")
            s.conn.commit()
        _clean()
        _exercise_pending_page(s)
        _clean()
        _exercise_exclude(s)
        _clean()
        s.enqueue(_sub("S1"))
        s.enqueue(_sub("S2"))
        s.save_grades([make_grade(submission_id="S1", status="auto")])
        assert s.get_status("S1") == "auto"
        assert s.bump_attempts(["S2"]) == {"S2": 1}
        assert s.try_acquire_worker_lock() is True
        cache = PgCacheStore(s.conn)
        cache.put_many([("k1", "h1", make_grade(submission_id="S1", status="auto"))])
        assert cache.get("k1", "h1").submission_id == "S1"
    finally:
        s.close()