"""Phase 2 task 1 ? the store layer.

SubmissionStore is the buffer between ingest (server 1) and grading (hourly
cron / server 2). Two implementations here:

  InMemorySubmissionStore  for fast tests (protocol conformance)
  SqliteStore              real SQL via stdlib sqlite3 (no extra deps)

Same schema shape for both; Postgres impl comes later using the same DDL.
All data here is SYNTHETIC (rule 9).
"""

from __future__ import annotations

import pytest

from gapi.schema import Grade, Submission
from gapi.store import (
    InMemorySubmissionStore,
    SqliteStore,
    SubmissionStore,
    apply_migrations,
)

pytestmark = pytest.mark.synthetic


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


# ------------------------------------------------------- InMemory protocol --

def test_in_memory_store_satisfies_protocol():
    assert isinstance(InMemorySubmissionStore(), SubmissionStore)


def test_in_memory_enqueue_is_idempotent():
    store = InMemorySubmissionStore()
    assert store.enqueue(_sub("S1")) is True
    assert store.enqueue(_sub("S1")) is False
    assert len(store.pending()) == 1


def test_in_memory_pending_filters_to_pending():
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1"))
    store.enqueue(_sub("S2"))
    store.save_grade(_grade("S1"))
    pending = store.pending()
    assert [s.submission_id for s in pending] == ["S2"]


def test_in_memory_pending_filtered_by_question():
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", qid="QA"))
    store.enqueue(_sub("S2", qid="QB"))
    store.enqueue(_sub("S3", qid="QA"))
    assert [s.submission_id for s in store.pending("QA")] == ["S1", "S3"]


def test_in_memory_pending_respects_limit():
    store = InMemorySubmissionStore()
    for i in range(5):
        store.enqueue(_sub(f"S{i}"))
    assert len(store.pending(limit=3)) == 3


def test_in_memory_status_transitions():
    store = InMemorySubmissionStore()
    assert store.get_status("NOPE") is None
    store.enqueue(_sub("S1"))
    assert store.get_status("S1") == "pending"
    store.save_grade(_grade("S1", status="auto"))
    assert store.get_status("S1") == "auto"
    store.enqueue(_sub("S2"))
    store.save_grade(_grade("S2", status="review"))
    assert store.get_status("S2") == "review"


def test_in_memory_grade_round_trip():
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1"))
    g = _grade("S1", item_ids=("R1", "R2"), flags=("retried",))
    store.save_grade(g)
    got = store.get_grade("S1")
    assert got == g


def test_in_memory_get_grade_unknown_returns_none():
    store = InMemorySubmissionStore()
    assert store.get_grade("NOPE") is None


def test_in_memory_pending_grouped_by_question():
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", qid="QA"))
    store.enqueue(_sub("S2", qid="QB"))
    store.enqueue(_sub("S3", qid="QA"))
    grouped = store.pending_grouped()
    assert set(grouped.keys()) == {"QA", "QB"}
    assert [s.submission_id for s in grouped["QA"]] == ["S1", "S3"]
    assert [s.submission_id for s in grouped["QB"]] == ["S2"]


def test_in_memory_pending_grouped_respects_total_limit():
    store = InMemorySubmissionStore()
    for i in range(5):
        store.enqueue(_sub(f"S{i}", qid="QA"))
    grouped = store.pending_grouped(limit=3)
    total = sum(len(v) for v in grouped.values())
    assert total == 3


# ------------------------------------------------------ SQLite via sqlite3 --

@pytest.fixture
def sqlite_store():
    s = SqliteStore(":memory:")
    apply_migrations(s.conn)
    yield s
    s.close()


def test_sqlite_store_satisfies_protocol(sqlite_store):
    assert isinstance(sqlite_store, SubmissionStore)


def test_sqlite_apply_migrations_is_idempotent(sqlite_store):
    apply_migrations(sqlite_store.conn)  # second call must not raise
    apply_migrations(sqlite_store.conn)


def test_sqlite_enqueue_idempotent(sqlite_store):
    assert sqlite_store.enqueue(_sub("S1")) is True
    assert sqlite_store.enqueue(_sub("S1")) is False
    assert len(sqlite_store.pending()) == 1


def test_sqlite_pending_filtered_and_limited(sqlite_store):
    sqlite_store.enqueue(_sub("S1", qid="QA"))
    sqlite_store.enqueue(_sub("S2", qid="QB"))
    sqlite_store.enqueue(_sub("S3", qid="QA"))
    assert [s.submission_id for s in sqlite_store.pending("QA")] == ["S1", "S3"]
    assert len(sqlite_store.pending(limit=2)) == 2


def test_sqlite_save_grade_updates_status_and_round_trips(sqlite_store):
    sqlite_store.enqueue(_sub("S1"))
    g = _grade("S1", item_ids=("R1", "R2"), flags=("retried",))
    sqlite_store.save_grade(g)
    assert sqlite_store.get_status("S1") == "auto"
    got = sqlite_store.get_grade("S1")
    assert got.item_ids == ["R1", "R2"]
    assert got.score == 1.0
    assert got.max_score == 1.5
    assert got.tier == 2
    assert got.flags == ["retried"]
    assert got.model == "m"
    assert got.prompt_version == "p1"


def test_sqlite_status_distinguishes_pending_review_auto(sqlite_store):
    sqlite_store.enqueue(_sub("S1"))
    sqlite_store.enqueue(_sub("S2"))
    assert sqlite_store.get_status("S1") == "pending"
    sqlite_store.save_grade(_grade("S1", status="review"))
    sqlite_store.save_grade(_grade("S2", status="auto"))
    assert sqlite_store.get_status("S1") == "review"
    assert sqlite_store.get_status("S2") == "auto"


def test_sqlite_get_status_unknown_returns_none(sqlite_store):
    assert sqlite_store.get_status("NOPE") is None


def test_sqlite_get_grade_unknown_returns_none(sqlite_store):
    assert sqlite_store.get_grade("NOPE") is None


def test_sqlite_pending_excludes_graded(sqlite_store):
    sqlite_store.enqueue(_sub("S1"))
    sqlite_store.enqueue(_sub("S2"))
    sqlite_store.save_grade(_grade("S1"))
    remaining = [s.submission_id for s in sqlite_store.pending()]
    assert remaining == ["S2"]


def test_sqlite_pending_grouped(sqlite_store):
    sqlite_store.enqueue(_sub("S1", qid="QA"))
    sqlite_store.enqueue(_sub("S2", qid="QB"))
    sqlite_store.enqueue(_sub("S3", qid="QA"))
    grouped = sqlite_store.pending_grouped()
    assert set(grouped.keys()) == {"QA", "QB"}
    assert [s.submission_id for s in grouped["QA"]] == ["S1", "S3"]


def test_sqlite_pending_grouped_total_limit(sqlite_store):
    for i in range(5):
        sqlite_store.enqueue(_sub(f"S{i}", qid="QA"))
    grouped = sqlite_store.pending_grouped(limit=3)
    assert sum(len(v) for v in grouped.values()) == 3
