"""Phase 2 task 20 - analytics functions work on a Postgres connection.

The analytics module must handle both sqlite3 and psycopg connections. Its SQL
uses ? placeholders and conn.execute() ? which only works for sqlite3. On
psycopg you need conn.cursor().execute() and %s placeholders.

Requires: $env:GAPI_TEST_PG_URL = "postgresql://postgres:<pw>@localhost:1411/gapi_test"
Without the env var, this module is skipped.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import os

import pytest

from gapi.analytics import (
    question_item_stats,
    score_histogram,
    sorted_submissions,
    student_report,
)
from gapi.pg_store import PgStore, apply_pg_migrations
from gapi.schema import Grade, Submission

if not os.environ.get("GAPI_TEST_PG_URL"):
    pytest.skip("GAPI_TEST_PG_URL not set; skipping Postgres analytics tests", allow_module_level=True)

pytestmark = [pytest.mark.synthetic, pytest.mark.postgres]


@pytest.fixture
def pg_store():
    import psycopg
    conn = psycopg.connect(os.environ["GAPI_TEST_PG_URL"], autocommit=False)
    apply_pg_migrations(conn)
    with conn.cursor() as cur:
        cur.execute("TRUNCATE cache_entries, grades, submissions RESTART IDENTITY")
    conn.commit()
    s = PgStore(conn)
    for sid, items, score in [("S1", ["R1", "R2"], 2.0),
                              ("S2", ["R1"], 1.0),
                              ("S3", [], 0.0)]:
        s.enqueue(Submission(
            submission_id=sid, student_id="STU", question_id="Q1", answer=f"a-{sid}",
        ))
        s.save_grade(Grade(
            submission_id=sid, item_ids=items, score=score, max_score=2.0,
            reason="r", tier=2, status="auto", flags=[],
            model="m", provider="p", prompt_version="p1", rubric_version="v1",
        ))
    yield s
    conn.close()


def test_pg_question_item_stats(pg_store):
    stats = question_item_stats(pg_store.conn, "Q1")
    assert stats["R1"]["earned"] == 2
    assert stats["R1"]["total"] == 3
    assert stats["R2"]["earned"] == 1
    assert stats["R2"]["missed"] == 2


def test_pg_score_histogram(pg_store):
    hist = score_histogram(pg_store.conn, "Q1", buckets=5)
    assert len(hist) == 5
    assert sum(hist) == 3


def test_pg_student_report(pg_store):
    report = student_report(pg_store.conn, "STU")
    assert report["n"] == 3
    assert report["total_score"] == 3.0
    assert report["total_max"] == 6.0


def test_pg_sorted_submissions(pg_store):
    ordered = sorted_submissions(pg_store.conn, "Q1")
    assert ordered == [("S1", 2.0), ("S2", 1.0), ("S3", 0.0)]
