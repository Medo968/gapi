"""Task 8: durable queue hardening tests.

Covers:
- FOR UPDATE SKIP LOCKED in PgStore.pending_page (SQL inspection)
- Migration 12 (queue_claims, idx_claims_expires, dead_letter_submissions) on SQLite & Postgres
- claim_submissions / release_claims / expire_claims on InMemory & SQLite
- Two-worker non-overlapping claims
- Kill-worker crash recovery (50 pending -> claim 50 ttl=1 -> grade 20 -> expire -> grade remaining 30)
- Retry storm (100 re-submissions of same submission_id -> 1 row & 1 grade)
- Dead-letter on attempts_exhausted (with healthy provider per K2 contract)
- GET /admin/dead-letter (+ tenant_id filter)
- Settings.worker_fetch default == 500
"""

from __future__ import annotations

import inspect
import time

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.config import Settings
from gapi.llm import LLMError, MockClient
from gapi.pg_store import PG_MIGRATIONS, PgStore
from gapi.schema import CALIBRATION_COUNT, CalibrationAnswer, Grade, Question, RubricItem, Submission
from gapi.store import (
    MIGRATIONS,
    InMemorySubmissionStore,
    SqliteStore,
    apply_migrations,
)
from gapi.worker import run_once


def _make_question(qid: str = "q1", exam_id: str = "e1") -> Question:
    return Question(
        question_id=qid,
        exam_id=exam_id,
        tenant_id="default",
        lang="en",
        text=f"Explain {qid}",
        rubric_version="v1",
        items=[
            RubricItem(id="R1", points=1.0, text_ar="نقطة 1", text_en="point 1"),
        ],
        calibration=[
            CalibrationAnswer(answer=f"cal {i}", item_ids=["R1"] if i % 2 == 0 else [])
            for i in range(CALIBRATION_COUNT)
        ],
        profile="text",
        tolerance=0.0,
    )


def _make_sub(sid: str, qid: str = "q1", student_id: str = "s1", answer: str = "4") -> Submission:
    return Submission(
        submission_id=sid,
        student_id=student_id,
        question_id=qid,
        answer=answer,
    )


def _sqlite_store(tmp_path) -> SqliteStore:
    s = SqliteStore(str(tmp_path / "task8.db"))
    apply_migrations(s.conn)
    return s


# ------------------------------------------------------- SQL & migrations ----

def test_pg_pending_page_uses_for_update_skip_locked():
    src = inspect.getsource(PgStore.pending_page)
    assert "FOR UPDATE SKIP LOCKED" in src
    assert "ORDER BY id ASC LIMIT %s FOR UPDATE SKIP LOCKED" in src


def test_migration_12_present_in_sqlite_and_pg():
    sqlite_versions = [v for v, _ in MIGRATIONS]
    pg_versions = [v for v, _ in PG_MIGRATIONS]
    assert 12 in sqlite_versions
    assert 12 in pg_versions


def test_migration_12_creates_tables_sqlite(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        tables = {
            r[0]
            for r in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "queue_claims" in tables
        assert "dead_letter_submissions" in tables
        indexes = {
            r[0]
            for r in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_claims_expires" in indexes
        ver = store.conn.execute(
            "SELECT MAX(version) FROM schema_migrations"
        ).fetchone()[0]
        assert ver >= 12
    finally:
        store.close()


def test_migration_12_pg_sql_emits_expected_ddl():
    mig_12_fn = dict(PG_MIGRATIONS)[12]
    statements: list[str] = []

    class FakeCur:
        def execute(self, sql, params=None):
            statements.append(sql)

    mig_12_fn(FakeCur())
    joined = "\n".join(statements)
    assert "queue_claims" in joined
    assert "TIMESTAMPTZ" in joined
    assert "idx_claims_expires" in joined
    assert "dead_letter_submissions" in joined
    assert "BIGSERIAL" in joined


def test_worker_fetch_default_is_500():
    s = Settings.from_env({})
    assert s.worker_fetch == 500
    assert s.claim_ttl_s == 600
    assert s.worker_id is None


# ------------------------------------------------------- claims lifecycle ----

@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_claim_release_expire_lifecycle(tmp_path, backend):
    store = InMemorySubmissionStore() if backend == "memory" else _sqlite_store(tmp_path)
    try:
        for i in range(10):
            store.enqueue(_make_sub(f"sub-{i}"))
        ids = [f"sub-{i}" for i in range(10)]

        # Worker A claims first 6
        assert store.claim_submissions(ids[:6], "worker-a", ttl_seconds=60) == 6
        # Worker B tries all 10; only gets the remaining 4 (non-overlapping)
        assert store.claim_submissions(ids, "worker-b", ttl_seconds=60) == 4
        assert store.get_claimed_ids(ids, "worker-a") == set(ids[:6])
        assert store.get_claimed_ids(ids, "worker-b") == set(ids[6:])

        # Worker B cannot release Worker A's claims
        assert store.release_claims(ids[:6], "worker-b") == 0
        # Worker A releases its own claims
        assert store.release_claims(ids[:6], "worker-a") == 6
        # Now Worker B can claim those 6
        assert store.claim_submissions(ids[:6], "worker-b", ttl_seconds=1) == 6

        time.sleep(1.1)
        expired = store.expire_claims()
        assert expired >= 6
        assert store.claim_submissions(ids[:6], "worker-a", ttl_seconds=60) == 6
    finally:
        store.close()


# -------------------------------------------------- crash recovery (50) ----

def test_kill_worker_crash_recovery(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        q = _make_question()
        for i in range(50):
            store.enqueue(_make_sub(f"sub-{i:03d}", answer=f"ans {i}"))

        all_ids = [f"sub-{i:03d}" for i in range(50)]
        # Worker 1 claims all 50 with TTL=1s
        assert store.claim_submissions(all_ids, "worker-1", ttl_seconds=1) == 50

        # Worker 1 grades 20 as 'auto' then "crashes" without releasing claims
        for i in range(20):
            store.save_grade(
                Grade(
                    submission_id=f"sub-{i:03d}",
                    item_ids=["R1"],
                    score=1.0,
                    max_score=1.0,
                    reason="ok",
                    tier=1,
                    status="auto",
                    flags=[],
                    model="mock",
                    provider="mock",
                    prompt_version="v1",
                    rubric_version="v1",
                )
            )

        # Before TTL expires, worker-2 sees 0 claimable rows among the remaining 30
        assert store.claim_submissions(all_ids[20:], "worker-2", ttl_seconds=60) == 0

        # Wait past TTL and expire stale claims
        time.sleep(1.1)
        assert store.expire_claims() == 50

        # Worker 2 runs and grades the remaining 30 pending rows
        stats = run_once(
            store,
            {"q1": q},
            lambda _q: MockClient(),
            model="mock",
            provider="mock",
            worker_id="worker-2",
            claim_ttl_s=60,
        )
        assert stats.graded == 30
        assert store.count_pending("q1") == 0

        # All 50 are graded exactly once
        for sid in all_ids:
            assert store.get_status(sid) == "auto"
            assert store.get_grade(sid) is not None
    finally:
        store.close()


# ----------------------------------------------------------- retry storm ----

def test_retry_storm_produces_single_row_and_grade(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        q = _make_question()
        sub = _make_sub("storm-1", answer="4")
        accepted = 0
        for _ in range(10):
            batch = [(sub, "default", "hash-abc") for _ in range(10)]
            results = store.enqueue_many_checked(batch)
            accepted += results.count("accepted")
        assert accepted == 1
        row_count = store.conn.execute(
            "SELECT COUNT(*) FROM submissions WHERE submission_id = ?",
            ("storm-1",),
        ).fetchone()[0]
        assert row_count == 1

        stats = run_once(
            store,
            {"q1": q},
            lambda _q: MockClient(),
            model="mock",
            provider="mock",
            worker_id="worker-storm",
        )
        assert stats.graded == 1
        grade_count = store.conn.execute(
            "SELECT COUNT(*) FROM grades WHERE submission_id = ?",
            ("storm-1",),
        ).fetchone()[0]
        assert grade_count == 1
    finally:
        store.close()


# ------------------------------------------------------------ dead letter ----

def test_attempts_exhausted_moves_to_dead_letter_and_leaves_pending(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        q1 = _make_question("q1")
        q2 = _make_question("q2")
        store.enqueue(_make_sub("good-1", qid="q1", answer="good answer"))
        store.enqueue(_make_sub("bad-1", qid="q2", answer="poison answer"))

        base_mock = MockClient()

        class PoisonClient:
            def complete(self, payload):
                text = payload if isinstance(payload, str) else str(payload)
                if "poison answer" in text:
                    raise LLMError("transient failure on poisoned row")
                return base_mock.complete(payload)

        # q1 succeeds in the same pass while q2 fails transiently.
        # Per K2 contract, had_success=True allows bumping bad-1's attempts.
        for pass_idx in range(2):
            if pass_idx > 0:
                store.enqueue(_make_sub(f"good-{pass_idx + 1}", qid="q1", answer=f"good answer {pass_idx + 1}"))
            run_once(
                store,
                {"q1": q1, "q2": q2},
                lambda _q: PoisonClient(),
                model="mock",
                provider="mock",
                batch_size=20,
                max_attempts=2,
                worker_id="worker-dl",
            )

        assert store.get_status("good-1") == "auto"
        assert store.get_status("bad-1") == "review"
        g = store.get_grade("bad-1")
        assert g is not None
        assert "attempts_exhausted" in g.flags
        assert store.get_dead_letter_count() == 1
        dl = store.list_dead_letter()
        assert len(dl) == 1
        assert dl[0]["submission_id"] == "bad-1"
        assert dl[0]["question_id"] == "q2"
        assert dl[0]["reason"] == "attempts_exhausted"
        assert dl[0]["attempts"] >= 2
    finally:
        store.close()


# ------------------------------------------------------ admin dead-letter ----

def test_admin_dead_letter_endpoint(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        store.move_to_dead_letter(
            "t1:sub-1", "q1", "t1", 3, ["llm_error", "attempts_exhausted"], "attempts_exhausted"
        )
        store.move_to_dead_letter(
            "t2:sub-2", "q2", "t2", 3, ["attempts_exhausted"], "attempts_exhausted"
        )
        app = create_app(store, admin_token="secret-admin")
        client = TestClient(app)

        # Unauthorized without header
        assert client.get("/admin/dead-letter").status_code == 401

        r = client.get("/admin/dead-letter", headers={"X-Admin-Token": "secret-admin"})
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 2
        assert len(body["items"]) == 2

        r_t1 = client.get(
            "/admin/dead-letter",
            params={"tenant_id": "t1"},
            headers={"X-Admin-Token": "secret-admin"},
        )
        assert r_t1.status_code == 200
        body_t1 = r_t1.json()
        assert body_t1["count"] == 2
        assert len(body_t1["items"]) == 1
        assert body_t1["items"][0]["tenant_id"] == "t1"
        assert body_t1["items"][0]["submission_id"] == "t1:sub-1"
    finally:
        store.close()
