"""J6 - pending-query partial index (migration 7), pending_question_ids /
count_pending helpers, idle-only unknown-question check. SYNTHETIC."""
from __future__ import annotations

import os

import pytest

import gapi.worker as worker_mod
from gapi.llm import MockClient
from gapi.schema import Submission
from gapi.store import SqliteStore, InMemorySubmissionStore, apply_migrations, MIGRATIONS

pytestmark = pytest.mark.synthetic


def _setup(tmp_path):
    db = tmp_path / "gapi.db"
    store = SqliteStore(str(db))
    apply_migrations(store.conn)
    return store


def test_sqlite_migration7_idempotent_and_helpers(tmp_path):
    store = _setup(tmp_path)
    versions = {r[0] for r in store.conn.execute("SELECT version FROM schema_migrations")}
    assert 7 in versions
    assert max(v for v, _ in MIGRATIONS) == 7
    idx = {r[0] for r in store.conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_submissions_pending" in idx
    assert "idx_submissions_q_status" in idx, "old index must be kept"
    for i in range(5):
        store.enqueue(Submission(submission_id=f"A{i}", student_id="S",
                                 question_id="Q1", answer=f"ans {i}"))
    store.enqueue(Submission(submission_id="B0", student_id="S",
                             question_id="Q2", answer="other"))
    assert store.pending_question_ids() == ["Q1", "Q2"]
    assert store.count_pending("Q1") == 5
    assert store.count_pending("Q2") == 1
    assert store.count_pending("QX") == 0
    apply_migrations(store.conn)
    apply_migrations(store.conn)
    assert store.count_pending("Q1") == 5, "rows must survive re-run"
    idx2 = {r[0] for r in store.conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_submissions_pending" in idx2


def test_inmemory_pending_helpers():
    s = InMemorySubmissionStore()
    s.enqueue(Submission(submission_id="A", student_id="S", question_id="Q1", answer="x"))
    s.enqueue(Submission(submission_id="B", student_id="S", question_id="Q2", answer="y"))
    assert s.pending_question_ids() == ["Q1", "Q2"]
    assert s.count_pending("Q1") == 1
    assert s.count_pending("QZ") == 0


class _CountingStore:
    def __init__(self, inner):
        self._inner = inner
        self.pqi_calls = 0

    def pending_question_ids(self):
        self.pqi_calls += 1
        return self._inner.pending_question_ids()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_unknown_check_idle_only(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    inner = _setup(tmp_path)
    for i in range(3):
        inner.enqueue(Submission(submission_id=f"K{i}", student_id="S",
                                 question_id="Q1", answer=f"known {i}"))
    inner.enqueue(Submission(submission_id="U0", student_id="S",
                             question_id="QX", answer="unknown"))
    spy = _CountingStore(inner)
    client = MockClient()
    worker_mod.run_once(spy, {"Q1": q}, lambda _q: client,
                        model="mock", provider="mock", batch_size=20)
    assert spy.pqi_calls == 0, "unknown check must NOT run when known work exists"
    worker_mod.run_once(spy, {"Q1": q}, lambda _q: client,
                        model="mock", provider="mock", batch_size=20)
    assert spy.pqi_calls == 1, "unknown check runs on the idle pass"
    assert inner.get_status("U0") == "pending"


@pytest.mark.postgres
def test_pg_pending_page_uses_partial_index():
    url = os.environ.get("GAPI_TEST_PG_URL")
    if not url:
        pytest.skip("needs GAPI_TEST_PG_URL")
    import psycopg
    from gapi.pg_store import apply_pg_migrations
    conn = psycopg.connect(url, autocommit=False)
    try:
        apply_pg_migrations(conn)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM submissions")
        conn.commit()
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO submissions (submission_id, student_id, question_id, answer, status) "
                "VALUES (%s,%s,%s,%s,'pending')",
                [(f"PG{i:06d}", "S", "QPG", "synthetic") for i in range(50000)],
            )
        conn.commit()
        with conn.cursor() as cur:
            cur.execute("ANALYZE submissions")
        conn.commit()
        with conn.cursor() as cur:
            cur.execute(
                "EXPLAIN SELECT id, submission_id, student_id, question_id, answer "
                "FROM submissions WHERE status='pending' AND question_id=%s AND id>%s "
                "ORDER BY id ASC LIMIT %s", ("QPG", 0, 20))
            plan = "\n".join(r[0] for r in cur.fetchall())
        assert "idx_submissions_pending" in plan, plan
    finally:
        conn.close()