"""Phase 2 task 6 - analytics (server 2).

Read-only reporting over submissions/grades tables. Answers "x students missed
Q3, y missed Q4" and supports score-band sorting.

Takes a DB-API connection (store.conn) and reads directly. No new store
methods; never mutates state.

SYNTHETIC test data only (rule 9).
"""

from __future__ import annotations

import json


def _parse_item_ids(raw) -> list[str]:
    if raw is None:
        return []
    try:
        parsed = json.loads(raw)
    except Exception:
        return []
    return parsed if isinstance(parsed, list) else []


def question_item_stats(conn, question_id: str, *, question=None, status: str | None = None) -> dict[str, dict]:
    """Per-item earned/missed counts for one question.

    Item universe: union of item IDs seen in ANY grade, plus question.item_ids
    when question is supplied (so rubric items that were never earned still
    show up).

    total = number of grades for that question (filtered by status if given)
    earned = how many of those grades earned the item
    missed = total - earned
    miss_rate = missed / total (0.0 when total == 0)
    """
    universe: set[str] = set()
    for row in conn.execute("SELECT item_ids FROM grades").fetchall():
        universe.update(_parse_item_ids(row[0]))
    if question is not None:
        universe.update(question.item_ids)

    sql = (
        "SELECT s.submission_id, g.item_ids, g.status "
        "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
        "WHERE s.question_id = ?"
    )
    params: list = [question_id]
    if status is not None:
        sql += " AND g.status = ?"
        params.append(status)
    rows = conn.execute(sql, params).fetchall()

    total = len(rows)
    counts = {item: 0 for item in universe}
    for _sid, item_ids_json, _st in rows:
        for item in _parse_item_ids(item_ids_json):
            if item in counts:
                counts[item] += 1

    return {
        item: {
            "earned": earned,
            "missed": total - earned,
            "total": total,
            "miss_rate": (total - earned) / total if total else 0.0,
        }
        for item, earned in counts.items()
    }


def score_histogram(conn, question_id: str, *, buckets: int = 5, status: str | None = None) -> list[int]:
    """Equal-width score bands from 0 to max_score. Top band is inclusive."""
    if buckets < 1:
        raise ValueError("buckets must be >= 1")

    sql = (
        "SELECT g.score, g.max_score "
        "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
        "WHERE s.question_id = ?"
    )
    params: list = [question_id]
    if status is not None:
        sql += " AND g.status = ?"
        params.append(status)
    rows = conn.execute(sql, params).fetchall()

    hist = [0] * buckets
    if not rows:
        return hist
    max_score = max(r[1] for r in rows)
    if max_score <= 0:
        hist[0] = len(rows)
        return hist
    band_width = max_score / buckets
    for score, _ in rows:
        if score >= max_score:
            idx = buckets - 1
        else:
            idx = int(score / band_width)
            if idx >= buckets:
                idx = buckets - 1
        hist[idx] += 1
    return hist


def student_report(conn, student_id: str) -> dict:
    """Aggregate scores across all questions for one student."""
    sql = (
        "SELECT s.submission_id, s.question_id, g.score, g.max_score, "
        "       g.item_ids, g.status "
        "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
        "WHERE s.student_id = ? ORDER BY s.received_at"
    )
    rows = conn.execute(sql, [student_id]).fetchall()
    total_score = sum(r[2] for r in rows) if rows else 0.0
    total_max = sum(r[3] for r in rows) if rows else 0.0
    submissions = [
        {
            "submission_id": r[0],
            "question_id": r[1],
            "score": r[2],
            "max_score": r[3],
            "item_ids": _parse_item_ids(r[4]),
            "status": r[5],
        }
        for r in rows
    ]
    return {
        "student_id": student_id,
        "n": len(rows),
        "total_score": total_score,
        "total_max": total_max,
        "submissions": submissions,
    }


def sorted_submissions(conn, question_id: str, *, status: str | None = None) -> list[tuple[str, float]]:
    """Return [(submission_id, score)] sorted by score descending."""
    sql = (
        "SELECT s.submission_id, g.score "
        "FROM submissions s JOIN grades g ON s.submission_id = g.submission_id "
        "WHERE s.question_id = ?"
    )
    params: list = [question_id]
    if status is not None:
        sql += " AND g.status = ?"
        params.append(status)
    sql += " ORDER BY g.score DESC"
    rows = conn.execute(sql, params).fetchall()
    return [(r[0], r[1]) for r in rows]
