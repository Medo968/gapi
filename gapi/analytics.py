"""Phase 2 task 6 - analytics (server 2).

Read-only reporting over submissions/grades tables. Answers "x students missed
Q3, y missed Q4" and supports score-band sorting.

Takes a DB-API connection (store.conn) and reads directly. No new store
methods; never mutates state.

SYNTHETIC test data only (rule 9).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys


def _exec(conn, sql: str, params=()):
    """Execute read-only SQL against sqlite3 or psycopg3.

    Dispatch by TYPE, not by hasattr(conn, "execute"): psycopg3's Connection
    also has .execute(), so hasattr would send psycopg down the sqlite path and
    leave the ? placeholders un-translated. Our SQL uses ? ; psycopg wants %s.
    """
    if isinstance(conn, sqlite3.Connection):
        return conn.execute(sql, params).fetchall()
    with conn.cursor() as cur:
        cur.execute(sql.replace("?", "%s"), params)
        return cur.fetchall()


def _parse_item_ids(raw) -> list[str]:
    """Accept item_ids from sqlite (JSON text) or psycopg (native list, JSONB)."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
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
    for row in _exec(conn, "SELECT item_ids FROM grades"):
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
    rows = _exec(conn, sql, params)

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
    rows = _exec(conn, sql, params)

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
    rows = _exec(conn, sql, [student_id])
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
    rows = _exec(conn, sql, params)
    return [(r[0], r[1]) for r in rows]

# ---------------------------------------------------------- CLI (P2-20) ------

def _render_item_stats_human(data: dict) -> None:
    if not data:
        print("(no items)")
        return
    print(f"{'ITEM':<8}{'EARNED':<8}{'MISSED':<8}{'TOTAL':<8}{'MISS_RATE':<10}")
    for item in sorted(data):
        row = data[item]
        print(f"{item:<8}{row['earned']:<8}{row['missed']:<8}"
              f"{row['total']:<8}{row['miss_rate']:.3f}")


def _render_histogram_human(data: list, buckets: int) -> None:
    print(f"{'BAND':<8}{'COUNT':<8}")
    for i, count in enumerate(data):
        print(f"{i:<8}{count:<8}")


def _render_student_human(data: dict) -> None:
    print(f"student_id: {data['student_id']}")
    print(f"n: {data['n']}")
    print(f"total: {data['total_score']:.2f} / {data['total_max']:.2f}")
    for sub in data["submissions"]:
        print(f"  {sub['submission_id']}  {sub['question_id']}  "
              f"score={sub['score']:.2f}/{sub['max_score']:.2f}  "
              f"status={sub['status']}  items={sub['item_ids']}")


def _render_sorted_human(data: list) -> None:
    for sid, score in data:
        print(f"{sid:<12}{score:.2f}")


def main(argv=None, env=None) -> int:
    parser = argparse.ArgumentParser(
        prog="gapi.analytics",
        description="GAPI analytics (read-only over the store)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_is = sub.add_parser("item-stats", help="per-item earned/missed counts")
    p_is.add_argument("question_id")
    p_is.add_argument("--question", default=None,
                      help="question JSON path to add unearned rubric items")
    p_is.add_argument("--status", choices=["auto", "review"], default=None)
    p_is.add_argument("--json", action="store_true", dest="json")

    p_h = sub.add_parser("histogram", help="score histogram")
    p_h.add_argument("question_id")
    p_h.add_argument("--buckets", type=int, default=5)
    p_h.add_argument("--status", choices=["auto", "review"], default=None)
    p_h.add_argument("--json", action="store_true", dest="json")

    p_s = sub.add_parser("student", help="per-student report")
    p_s.add_argument("student_id")
    p_s.add_argument("--json", action="store_true", dest="json")

    p_so = sub.add_parser("sorted", help="submissions sorted by score desc")
    p_so.add_argument("question_id")
    p_so.add_argument("--status", choices=["auto", "review"], default=None)
    p_so.add_argument("--json", action="store_true", dest="json")

    args = parser.parse_args(argv)

    from .config import ConfigError, Settings
    from .rubric import load_question
    from .store import open_store

    try:
        settings = Settings.from_env(env)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    store = open_store(settings.store_path)
    try:
        if args.cmd == "item-stats":
            question = load_question(args.question) if args.question else None
            data = question_item_stats(store.conn, args.question_id,
                                       question=question, status=args.status)
            if args.json:
                print(json.dumps(data, ensure_ascii=False))
            else:
                _render_item_stats_human(data)
        elif args.cmd == "histogram":
            data = score_histogram(store.conn, args.question_id,
                                   buckets=args.buckets, status=args.status)
            if args.json:
                print(json.dumps(data))
            else:
                _render_histogram_human(data, args.buckets)
        elif args.cmd == "student":
            data = student_report(store.conn, args.student_id)
            if args.json:
                print(json.dumps(data, ensure_ascii=False))
            else:
                _render_student_human(data)
        elif args.cmd == "sorted":
            data = sorted_submissions(store.conn, args.question_id,
                                      status=args.status)
            if args.json:
                print(json.dumps([[sid, sc] for sid, sc in data],
                                 ensure_ascii=False))
            else:
                _render_sorted_human(data)
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

