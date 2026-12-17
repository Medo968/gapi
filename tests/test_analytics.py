"""Phase 2 task 6 - analytics (server 2).

Read-only reporting over submissions/grades tables. Answers "x students missed
Q3, y missed Q4" and supports score-band sorting.

Takes a DB-API connection (store.conn) and reads directly. No new store
methods; never mutates state.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest

from gapi.analytics import (
    question_item_stats,
    score_histogram,
    sorted_submissions,
    student_report,
)
from gapi.schema import Grade, Submission
from gapi.store import SqliteStore, apply_migrations

pytestmark = pytest.mark.synthetic


@pytest.fixture
def sqlite_store():
    s = SqliteStore(":memory:")
    apply_migrations(s.conn)
    yield s
    s.close()


def _add_grade(store, qid, sid, items, score, *,
               max_score=2.0, status="auto", student="STU", answer="x"):
    store.enqueue(Submission(
        submission_id=sid, student_id=student, question_id=qid, answer=answer,
    ))
    grade = Grade(
        submission_id=sid, item_ids=list(items), score=score, max_score=max_score,
        reason="r", tier=2, status=status, flags=[],
        model="m", provider="p", prompt_version="p1", rubric_version="v1",
    )
    store.save_grade(grade)


# ---- question_item_stats ----

def test_item_stats_earned_and_missed_counts(sqlite_store):
    _add_grade(sqlite_store, "Q1", "S1", ("R1", "R2"), 2.0)
    _add_grade(sqlite_store, "Q1", "S2", ("R1",), 1.0)
    _add_grade(sqlite_store, "Q1", "S3", (), 0.0)

    stats = question_item_stats(sqlite_store.conn, "Q1")
    assert stats["R1"]["earned"] == 2
    assert stats["R1"]["missed"] == 1
    assert stats["R1"]["total"] == 3
    assert stats["R1"]["miss_rate"] == pytest.approx(1 / 3)
    assert stats["R2"]["earned"] == 1
    assert stats["R2"]["missed"] == 2
    assert stats["R2"]["miss_rate"] == pytest.approx(2 / 3)


def test_item_stats_only_counts_the_named_question(sqlite_store):
    _add_grade(sqlite_store, "Q1", "S1", ("R1",), 1.0)
    _add_grade(sqlite_store, "Q2", "S2", ("R1", "R2"), 2.0)
    stats = question_item_stats(sqlite_store.conn, "Q1")
    assert stats["R1"]["total"] == 1
    assert stats["R2"]["earned"] == 0
    assert stats["R2"]["total"] == 1


def test_item_stats_with_question_shows_unearned_rubric_items(sqlite_store, make_question):
    q = make_question("text")
    _add_grade(sqlite_store, q.question_id, "S1", ("R1",), 1.0)
    stats = question_item_stats(sqlite_store.conn, q.question_id, question=q)
    assert set(stats.keys()) == {"R1", "R2"}
    assert stats["R2"]["earned"] == 0
    assert stats["R2"]["miss_rate"] == 1.0


def test_item_stats_status_filter(sqlite_store):
    _add_grade(sqlite_store, "Q1", "S1", ("R1",), 1.0, status="auto")
    _add_grade(sqlite_store, "Q1", "S2", ("R1", "R2"), 2.0, status="review")
    auto_only = question_item_stats(sqlite_store.conn, "Q1", status="auto")
    assert auto_only["R1"]["total"] == 1
    both = question_item_stats(sqlite_store.conn, "Q1")
    assert both["R1"]["total"] == 2


def test_item_stats_empty_returns_empty(sqlite_store):
    assert question_item_stats(sqlite_store.conn, "Q1") == {}


# ---- score_histogram ----

def test_score_histogram_5_equal_buckets(sqlite_store):
    _add_grade(sqlite_store, "Q1", "S1", (), 0.0, max_score=2.0)
    _add_grade(sqlite_store, "Q1", "S2", (), 0.5, max_score=2.0)
    _add_grade(sqlite_store, "Q1", "S3", (), 1.0, max_score=2.0)
    _add_grade(sqlite_store, "Q1", "S4", (), 1.5, max_score=2.0)
    _add_grade(sqlite_store, "Q1", "S5", (), 2.0, max_score=2.0)
    hist = score_histogram(sqlite_store.conn, "Q1", buckets=5)
    assert hist == [1, 1, 1, 1, 1]


def test_score_histogram_top_band_inclusive(sqlite_store):
    _add_grade(sqlite_store, "Q1", "S1", (), 2.0, max_score=2.0)
    hist = score_histogram(sqlite_store.conn, "Q1", buckets=5)
    assert hist[-1] == 1
    assert sum(hist) == 1


def test_score_histogram_empty_returns_zeros(sqlite_store):
    hist = score_histogram(sqlite_store.conn, "Q1", buckets=4)
    assert hist == [0, 0, 0, 0]


# ---- student_report ----

def test_student_report_aggregates_across_questions(sqlite_store):
    _add_grade(sqlite_store, "Q1", "S1", ("R1",), 1.0, max_score=2.0, student="STU-A")
    _add_grade(sqlite_store, "Q2", "S2", ("R1", "R2"), 2.0, max_score=2.0, student="STU-A")
    _add_grade(sqlite_store, "Q1", "S3", ("R1",), 1.0, max_score=2.0, student="STU-B")
    report = student_report(sqlite_store.conn, "STU-A")
    assert report["n"] == 2
    assert report["total_score"] == 3.0
    assert report["total_max"] == 4.0
    assert len(report["submissions"]) == 2


def test_student_report_unknown_student(sqlite_store):
    report = student_report(sqlite_store.conn, "NOBODY")
    assert report["n"] == 0
    assert report["submissions"] == []
    assert report["total_score"] == 0.0
    assert report["total_max"] == 0.0


# ---- sorted_submissions ----

def test_sorted_submissions_descending(sqlite_store):
    _add_grade(sqlite_store, "Q1", "S1", (), 1.0, max_score=2.0)
    _add_grade(sqlite_store, "Q1", "S2", (), 2.0, max_score=2.0)
    _add_grade(sqlite_store, "Q1", "S3", (), 0.5, max_score=2.0)
    ordered = sorted_submissions(sqlite_store.conn, "Q1")
    assert [sid for sid, _ in ordered] == ["S2", "S1", "S3"]
    assert [score for _, score in ordered] == [2.0, 1.0, 0.5]


def test_sorted_submissions_status_filter(sqlite_store):
    _add_grade(sqlite_store, "Q1", "S1", (), 1.0, status="auto")
    _add_grade(sqlite_store, "Q1", "S2", (), 2.0, status="review")
    auto_only = sorted_submissions(sqlite_store.conn, "Q1", status="auto")
    assert [sid for sid, _ in auto_only] == ["S1"]
