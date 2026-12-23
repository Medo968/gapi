"""N2 - WAL replay must respect daily limits. SYNTHETIC."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from gapi import wal as _wal
from gapi.api import create_app
from gapi.pg_store import PgStore, apply_pg_migrations
from gapi.store import InMemorySubmissionStore, SqliteStore, apply_migrations
from gapi.tenant_auth import sign

pytestmark = pytest.mark.synthetic

DAY_D = "2026-12-20"
DAY_D_TS = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc).timestamp()
DAY_D_PLUS_1 = "2026-12-21"


def _register_tenant(store, *, daily_answer_limit=1, daily_char_limit=None):
    store.create_tenant("t1", "Tenant 1", "k1", "s1")
    store.set_tenant_limits(
        "t1",
        daily_answer_limit=daily_answer_limit,
        daily_char_limit=daily_char_limit,
    )


def _get_usage(store, tenant_id, day):
    if isinstance(store, InMemorySubmissionStore):
        return getattr(store, "_usage", {}).get((tenant_id, day), (0, 0))
    if isinstance(store, SqliteStore):
        row = store.conn.execute(
            "SELECT answers, chars FROM tenant_usage WHERE tenant_id = ? AND day = ?",
            (tenant_id, day),
        ).fetchone()
        return (row[0], row[1]) if row else (0, 0)
    with store.conn.cursor() as cur:
        cur.execute(
            "SELECT answers, chars FROM tenant_usage WHERE tenant_id = %s AND day = %s",
            (tenant_id, day),
        )
        row = cur.fetchone()
    return (row[0], row[1]) if row else (0, 0)


def _signed_post(client, body_dict, *, key_id="k1", secret="s1", ts=int(DAY_D_TS)):
    body = json.dumps(body_dict).encode("utf-8")
    sig = sign(secret, ts, "POST", "/v1/submissions", "", body)
    headers = {
        "X-GAPI-Key": key_id,
        "X-GAPI-Timestamp": str(ts),
        "X-GAPI-Signature": sig,
        "Content-Type": "application/json",
    }
    return client.post("/v1/submissions", content=body, headers=headers)


@pytest.fixture(params=["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request, tmp_path):
    kind = request.param
    if kind == "memory":
        yield InMemorySubmissionStore()
    elif kind == "sqlite":
        s = SqliteStore(str(tmp_path / "gapi.db"))
        apply_migrations(s.conn)
        yield s
    else:
        url = os.environ.get("GAPI_TEST_PG_URL")
        if not url:
            pytest.skip("GAPI_TEST_PG_URL not set")
        import psycopg
        conn = psycopg.connect(url, autocommit=False)
        apply_pg_migrations(conn)
        with conn.cursor() as cur:
            cur.execute("TRUNCATE submissions, grades, tenant_usage, tenants, cache_entries CASCADE")
        conn.commit()
        s = PgStore(conn)
        yield s
        conn.close()


# 1. Reproduction of problem 4: limit 1, POST 3 answers -> 1 accepted, 2 rejected daily_limit,
#    1 pending. replay_into_store then leaves still exactly 1 pending.
def test_replay_respects_daily_limit_after_api_rejections(store, tmp_path):
    wal_root = tmp_path / "wal"
    _register_tenant(store, daily_answer_limit=1)
    app = create_app(store, wal_root=wal_root, tenant_auth=True, clock=lambda: DAY_D_TS)
    client = TestClient(app)

    r = _signed_post(
        client,
        {
            "submissions": [
                {"submission_id": "s1", "student_id": "st1", "question_id": "Q1", "answer": "a1"},
                {"submission_id": "s2", "student_id": "st1", "question_id": "Q1", "answer": "a2"},
                {"submission_id": "s3", "student_id": "st1", "question_id": "Q1", "answer": "a3"},
            ]
        },
    )
    assert r.status_code == 202
    data = r.json()
    assert data["accepted"] == ["s1"]
    assert [x["submission_id"] for x in data["rejected"]] == ["s2", "s3"]
    assert all(x["reason"] == "daily_limit" for x in data["rejected"])
    assert len(store.pending()) == 1

    replayed = _wal.replay_into_store(wal_root, store)
    assert replayed == 0
    assert len(store.pending()) == 1
    assert _get_usage(store, "t1", DAY_D) == (1, 2)


# 2. Crash between WAL write and store write, tenant under its limit:
#    replay accepts the rows and records usage once.
def test_replay_crash_under_limit_accepts_and_records_usage(store, tmp_path):
    wal_root = tmp_path / "wal"
    _register_tenant(store, daily_answer_limit=5, daily_char_limit=100)
    _wal.append_submissions(
        wal_root,
        [
            {
                "submission_id": "t1:c1",
                "student_id": "st1",
                "question_id": "Q1",
                "answer": "hello",
                "tenant_id": "t1",
                "content_hash": "h1",
                "day": DAY_D,
            },
            {
                "submission_id": "t1:c2",
                "student_id": "st1",
                "question_id": "Q1",
                "answer": "world!",
                "tenant_id": "t1",
                "content_hash": "h2",
                "day": DAY_D,
            },
        ],
    )

    replayed = _wal.replay_into_store(wal_root, store)
    assert replayed == 2
    assert len(store.pending()) == 2
    assert _get_usage(store, "t1", DAY_D) == (2, len("hello") + len("world!"))


# 3. Replaying the same file twice changes neither rows nor usage.
def test_replay_twice_is_idempotent(store, tmp_path):
    wal_root = tmp_path / "wal"
    _register_tenant(store, daily_answer_limit=5, daily_char_limit=100)
    _wal.append_submissions(
        wal_root,
        [
            {
                "submission_id": "t1:r1",
                "student_id": "st1",
                "question_id": "Q1",
                "answer": "abc",
                "tenant_id": "t1",
                "content_hash": "h1",
                "day": DAY_D,
            },
        ],
    )
    assert _wal.replay_into_store(wal_root, store) == 1
    assert len(store.pending()) == 1
    assert _get_usage(store, "t1", DAY_D) == (1, 3)

    assert _wal.replay_into_store(wal_root, store) == 0
    assert len(store.pending()) == 1
    assert _get_usage(store, "t1", DAY_D) == (1, 3)


# 4. A line written on day D and replayed on day D+1 counts against day D.
def test_replay_counts_against_wal_day_not_replay_day(store, tmp_path):
    wal_root = tmp_path / "wal"
    _register_tenant(store, daily_answer_limit=2, daily_char_limit=100)
    app = create_app(store, wal_root=wal_root, tenant_auth=True, clock=lambda: DAY_D_TS)
    client = TestClient(app)

    r = _signed_post(
        client,
        {
            "submissions": [
                {"submission_id": "d1", "student_id": "st1", "question_id": "Q1", "answer": "dayD"},
            ]
        },
        ts=int(DAY_D_TS),
    )
    assert r.status_code == 202
    assert r.json()["accepted"] == ["d1"]

    _wal.append_submissions(
        wal_root,
        [
            {
                "submission_id": "t1:d2",
                "student_id": "st1",
                "question_id": "Q1",
                "answer": "late",
                "tenant_id": "t1",
                "content_hash": "hd2",
                "day": DAY_D,
            },
        ],
    )

    replayed = _wal.replay_into_store(wal_root, store)
    assert replayed == 1
    assert _get_usage(store, "t1", DAY_D) == (2, len("dayD") + len("late"))
    assert _get_usage(store, "t1", DAY_D_PLUS_1) == (0, 0)


# 5. An old WAL line without the new field ("day") still replays.
def test_replay_old_wal_line_without_day_still_replays(store, tmp_path):
    wal_root = tmp_path / "wal"
    wal_root.mkdir(parents=True, exist_ok=True)
    wal_file = wal_root / "wal-2026122012.jsonl"
    wal_file.write_text(
        json.dumps(
            {
                "submission_id": "t1:old1",
                "student_id": "st1",
                "question_id": "Q1",
                "answer": "legacy",
                "tenant_id": "t1",
                "content_hash": "hold1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _register_tenant(store, daily_answer_limit=1)
    replayed = _wal.replay_into_store(wal_root, store)
    assert replayed == 1
    assert len(store.pending()) == 1
