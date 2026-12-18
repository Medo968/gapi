"""Phase 2 task 20 - analytics CLI (python -m gapi.analytics).

Subcommands: item-stats, histogram, student, sorted.
Human-readable by default; --json for machine parsing.
Strictly read-only ? never modifies the submissions or grades tables.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import json

import pytest

from gapi.analytics import main as analytics_main
from gapi.schema import Grade, Submission
from gapi.store import SqliteStore, apply_migrations

pytestmark = pytest.mark.synthetic


def _setup_db(tmp_path, extra_review=False):
    db = str(tmp_path / "g.db")
    s = SqliteStore(db)
    apply_migrations(s.conn)
    rows = [
        ("S1", ["R1", "R2"], 2.0, "auto"),
        ("S2", ["R1"], 1.0, "auto"),
        ("S3", [], 0.0, "auto"),
    ]
    if extra_review:
        rows.append(("S4", ["R1"], 1.0, "review"))
    for sid, items, score, status in rows:
        s.enqueue(Submission(
            submission_id=sid, student_id="STU", question_id="Q1", answer=f"a-{sid}",
        ))
        s.save_grade(Grade(
            submission_id=sid, item_ids=items, score=score, max_score=2.0,
            reason="r", tier=2, status=status, flags=[],
            model="m", provider="p", prompt_version="p1", rubric_version="v1",
        ))
    s.close()
    return db


def _run(argv, db):
    """Call main() with a Settings pointing at db. Returns (rc, captured stdout)."""
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = analytics_main(argv, env={"GAPI_STORE_PATH": db})
    return rc, buf.getvalue()


# ---- item-stats ----

def test_item_stats_json_output(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["item-stats", "Q1", "--json"], db)
    assert rc == 0
    data = json.loads(out)
    assert set(data) >= {"R1", "R2"}
    assert data["R1"]["earned"] == 2
    assert data["R1"]["missed"] == 1
    assert data["R1"]["total"] == 3
    assert data["R2"]["earned"] == 1
    assert data["R2"]["missed"] == 2


def test_item_stats_human_output(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["item-stats", "Q1"], db)
    assert rc == 0
    assert "R1" in out
    assert "R2" in out
    assert "ITEM" in out or "item" in out.lower()


def test_item_stats_status_filter(tmp_path):
    db = _setup_db(tmp_path, extra_review=True)
    rc, out = _run(["item-stats", "Q1", "--status", "auto", "--json"], db)
    data = json.loads(out)
    assert data["R1"]["total"] == 3  # review row excluded

    rc, out = _run(["item-stats", "Q1", "--json"], db)
    data = json.loads(out)
    assert data["R1"]["total"] == 4  # review row included


def test_item_stats_with_question_path_adds_unearned_items(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["item-stats", "Q1", "--question", "samples/question_ar.json", "--json"], db)
    assert rc == 0
    data = json.loads(out)
    # samples/question_ar.json has R1 and R2; both should show even if never earned
    assert "R1" in data
    assert "R2" in data


# ---- histogram ----

def test_histogram_json_output(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["histogram", "Q1", "--json"], db)
    assert rc == 0
    data = json.loads(out)
    assert isinstance(data, list)
    assert sum(data) == 3


def test_histogram_human_output(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["histogram", "Q1"], db)
    assert rc == 0
    assert "band" in out.lower() or "0" in out


def test_histogram_buckets_arg(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["histogram", "Q1", "--buckets", "4", "--json"], db)
    data = json.loads(out)
    assert len(data) == 4


# ---- student ----

def test_student_json_output(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["student", "STU", "--json"], db)
    assert rc == 0
    data = json.loads(out)
    assert data["student_id"] == "STU"
    assert data["n"] == 3
    assert data["total_score"] == 3.0
    assert data["total_max"] == 6.0
    assert len(data["submissions"]) == 3


def test_student_unknown(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["student", "NOBODY", "--json"], db)
    assert rc == 0
    data = json.loads(out)
    assert data["n"] == 0
    assert data["submissions"] == []


def test_student_human_output(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["student", "STU"], db)
    assert rc == 0
    assert "STU" in out


# ---- sorted ----

def test_sorted_json_output(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["sorted", "Q1", "--json"], db)
    assert rc == 0
    data = json.loads(out)
    assert data == [["S1", 2.0], ["S2", 1.0], ["S3", 0.0]]


def test_sorted_status_filter(tmp_path):
    db = _setup_db(tmp_path, extra_review=True)
    rc, out = _run(["sorted", "Q1", "--status", "auto", "--json"], db)
    data = json.loads(out)
    assert all(sid != "S4" for sid, _ in data)


def test_sorted_human_output(tmp_path):
    db = _setup_db(tmp_path)
    rc, out = _run(["sorted", "Q1"], db)
    assert rc == 0
    assert "S1" in out
    assert "2.00" in out or "2.0" in out


# ---- error handling ----

def test_config_error_exit_2(tmp_path):
    db = _setup_db(tmp_path)
    rc = analytics_main(["item-stats", "Q1"], env={
        "GAPI_STORE_PATH": db, "GAPI_PROVIDER": "nope",
    })
    assert rc == 2


def test_unknown_subcommand_exit_2():
    # argparse will sys.exit(2); capture and check
    with pytest.raises(SystemExit) as exc:
        analytics_main(["bogus-subcommand"], env={"GAPI_PROVIDER": "mock"})
    assert exc.value.code == 2


# ---- read-only guarantee ----

def test_read_only_no_mutations(tmp_path):
    import sqlite3
    db = _setup_db(tmp_path)
    c = sqlite3.connect(db)
    n_sub_before = c.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
    n_grade_before = c.execute("SELECT COUNT(*) FROM grades").fetchone()[0]
    c.close()

    for argv in (["item-stats", "Q1"], ["histogram", "Q1"],
                 ["student", "STU"], ["sorted", "Q1"]):
        rc, _ = _run(argv, db)
        assert rc == 0

    c = sqlite3.connect(db)
    n_sub_after = c.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
    n_grade_after = c.execute("SELECT COUNT(*) FROM grades").fetchone()[0]
    c.close()

    assert n_sub_before == n_sub_after
    assert n_grade_before == n_grade_after
