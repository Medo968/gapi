import pytest
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore, SqliteStore, apply_migrations


def _sub(sid: str, ans: str = "abc", qid: str = "Q1") -> Submission:
    return Submission(submission_id=sid, student_id=f"stu_{sid}", question_id=qid, answer=ans)


def _is_pg(store) -> bool:
    from gapi.pg_store import PgStore
    return isinstance(store, PgStore)


def _exercise_usage_lifecycle(store):
    day = "2026-12-20"
    tid = "tenant_r3"

    # 1. No limits set: accept 5 answers with known lengths (total chars = 3+4+5+6+7 = 25)
    answers = ["a" * (3 + i) for i in range(5)]
    expected_chars = sum(len(a) for a in answers)
    batch_5 = [
        (_sub(f"r3_s{i}", answers[i]), tid, f"h_{i}", day, len(answers[i]), None, None)
        for i in range(5)
    ]
    res_5 = store.enqueue_many_checked(batch_5)
    assert res_5 == ["accepted"] * 5

    # Duplicate and conflict should NOT count toward usage
    dup_res = store.enqueue_checked(_sub("r3_s0", answers[0]), tenant_id=tid, content_hash="h_0", day=day, answer_chars=len(answers[0]))
    assert dup_res == "duplicate"
    conf_res = store.enqueue_checked(_sub("r3_s0", "different"), tenant_id=tid, content_hash="h_other", day=day, answer_chars=9)
    assert conf_res == "conflict"

    # 2. Now set daily_answer_limit=6 and accept 1 more -> 6th accepted, 7th is daily_limit
    res_6 = store.enqueue_checked(
        _sub("r3_s5", "xy"),
        tenant_id=tid,
        content_hash="h_5",
        day=day,
        answer_chars=2,
        max_answers=6,
        max_chars=None,
    )
    assert res_6 == "accepted"

    res_7 = store.enqueue_checked(
        _sub("r3_s6", "z"),
        tenant_id=tid,
        content_hash="h_6",
        day=day,
        answer_chars=1,
        max_answers=6,
        max_chars=None,
    )
    assert res_7 == "daily_limit"

    if hasattr(store, "_usage"):
        used_a, used_c = store._usage[(tid, day)]
        assert used_a == 6
        assert used_c == expected_chars + 2
    elif _is_pg(store):
        with store.conn.cursor() as cur:
            cur.execute(
                "SELECT answers, chars FROM tenant_usage WHERE tenant_id = %s AND day = %s",
                (tid, day),
            )
            row = cur.fetchone()
        assert row == (6, expected_chars + 2)
    elif hasattr(store, "conn"):
        row = store.conn.execute(
            "SELECT answers, chars FROM tenant_usage WHERE tenant_id = ? AND day = ?",
            (tid, day),
        ).fetchone()
        assert row == (6, expected_chars + 2)


@pytest.mark.synthetic
def test_r3_usage_in_memory():
    _exercise_usage_lifecycle(InMemorySubmissionStore())


@pytest.mark.synthetic
def test_r3_usage_sqlite(tmp_path):
    st = SqliteStore(str(tmp_path / "r3.db"))
    apply_migrations(st.conn)
    try:
        _exercise_usage_lifecycle(st)
    finally:
        st.close()


@pytest.mark.synthetic
@pytest.mark.postgres
def test_r3_usage_postgres_placeholder():
    import os
    url = os.environ.get("GAPI_TEST_PG_URL")
    if not url:
        pytest.skip("GAPI_TEST_PG_URL not set")
    from gapi.store import open_store
    st = open_store(url)
    try:
        with st.conn.cursor() as cur:
            cur.execute("TRUNCATE submissions, tenant_usage")
        st.conn.commit()
        _exercise_usage_lifecycle(st)
    finally:
        st.close()
