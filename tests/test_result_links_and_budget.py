"""Task 11 -- Student result links + per-exam daily token budget tests.

SYNTHETIC data only.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import gapi.worker as worker_mod
from gapi.api import create_app
from gapi.budget import Budget, BudgetExceeded, ExamBudgetExceeded
from gapi.config import Settings
from gapi.exam_box import ExamBoxConfig
from gapi.llm import LLMReply, MockClient, TokenUsage
from gapi.pg_store import PG_MIGRATIONS
from gapi.schema import CALIBRATION_COUNT, CalibrationAnswer, Grade, Question, RubricItem, Submission
from gapi.store import MIGRATIONS, InMemorySubmissionStore, SqliteStore, apply_migrations
from gapi.tenant_auth import sign
from gapi.tenants import namespaced

pytestmark = pytest.mark.synthetic

_SECRET = "unit-test-result-link-secret-0123456789"
_ADMIN = "unit-test-admin-token"


def _make_question(qid: str, exam_id: str, tenant_id: str = "t-a") -> Question:
    return Question(
        question_id=qid,
        exam_id=exam_id,
        tenant_id=tenant_id,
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


def _signed_headers(
    secret: str,
    key_id: str,
    method: str,
    path: str,
    query: str = "",
    body: bytes = b"",
    ts: int | None = None,
) -> dict:
    stamp = int(time.time()) if ts is None else int(ts)
    sig = sign(secret, stamp, method, path, query, body)
    return {
        "X-Gapi-Key": key_id,
        "X-Gapi-Timestamp": str(stamp),
        "X-Gapi-Signature": sig,
        "Content-Type": "application/json",
    }


def _signed_post(
    client: TestClient,
    secret: str,
    key_id: str,
    path: str,
    payload: dict | None = None,
    ts: int | None = None,
):
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    return client.post(path, content=body, headers=_signed_headers(secret, key_id, "POST", path, "", body, ts=ts))


def _signed_delete(
    client: TestClient,
    secret: str,
    key_id: str,
    path: str,
    ts: int | None = None,
):
    return client.delete(path, headers=_signed_headers(secret, key_id, "DELETE", path, "", b"", ts=ts))


def _sqlite_store(tmp_path) -> SqliteStore:
    s = SqliteStore(str(tmp_path / "task11.db"))
    apply_migrations(s.conn)
    return s


def _make_grade(sid: str, *, score: float = 1.0, max_score: float = 1.0) -> Grade:
    return Grade(
        submission_id=sid,
        item_ids=["R1"],
        score=score,
        max_score=max_score,
        reason="ok",
        tier=2,
        status="auto",
        flags=[],
        model="mock",
        provider="mock",
        prompt_version="v1",
        rubric_version="v1",
    )


class _FixedTokenClient:
    """Returns valid grading reply consuming exactly ``tokens_per_call``."""

    def __init__(self, tokens_per_call: int):
        self.tokens_per_call = tokens_per_call
        self.calls = 0
        self._inner = MockClient(mode="full")

    def complete(self, prompt: str) -> LLMReply:
        self.calls += 1
        base = self._inner.complete(prompt)
        return LLMReply(
            text=base.text,
            model=base.model,
            provider=base.provider,
            usage=TokenUsage(
                prompt_tokens=self.tokens_per_call // 2,
                completion_tokens=self.tokens_per_call - (self.tokens_per_call // 2),
                total_tokens=self.tokens_per_call,
            ),
        )


# ------------------------------------------------------- migrations & env ----

def test_migrations_13_and_14_present():
    assert 13 in [v for v, _ in MIGRATIONS]
    assert 14 in [v for v, _ in MIGRATIONS]
    assert 13 in [v for v, _ in PG_MIGRATIONS]
    assert 14 in [v for v, _ in PG_MIGRATIONS]


def test_result_link_secret_env_var():
    assert Settings.from_env({}).result_link_secret is None
    assert Settings.from_env({"GAPI_RESULT_LINK_SECRET": "abc"}).result_link_secret == "abc"


# --------------------------------------------------- student result links ----

def test_result_link_mint_fetch_tamper_revoke_and_admin(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        t_a = store.create_tenant("t-a", "Tenant A", "k-a", "sec-a" * 8)
        t_b = store.create_tenant("t-b", "Tenant B", "k-b", "sec-b" * 8)
        q = _make_question("q1", "ex1", tenant_id="t-a")
        store.save_question("t-a", q)
        ns_sid = namespaced("t-a", "sub-1")
        store.enqueue_checked(
            Submission(submission_id=ns_sid, student_id="stu-1", question_id="q1", answer="my answer"),
            tenant_id="t-a",
            content_hash="h1",
        )
        store.save_grade(_make_grade(ns_sid))

        now_box = [1_700_000_000.0]
        app = create_app(
            store,
            tenant_auth=True,
            admin_token=_ADMIN,
            result_link_secret=_SECRET,
            clock=lambda: now_box[0],
        )
        client = TestClient(app)

        # Cross-tenant mint -> 404
        r_cross = _signed_post(client, t_b.secret, t_b.key_id, "/v1/students/sub-1/result-link", {}, ts=int(now_box[0]))
        assert r_cross.status_code == 404

        # Tenant A mints
        r_mint = _signed_post(client, t_a.secret, t_a.key_id, "/v1/students/sub-1/result-link", {"ttl_seconds": 3600}, ts=int(now_box[0]))
        assert r_mint.status_code == 200
        minted = r_mint.json()
        raw_token = minted["token"]
        assert raw_token
        assert minted["url"] == f"/v1/student-results/{raw_token}"
        assert minted["expires_at"]

        # Student GET without any auth header works
        r_get = client.get(f"/v1/student-results/{raw_token}")
        assert r_get.status_code == 200
        body = r_get.json()
        assert body["grade"]["submission_id"] == ns_sid
        assert body["student_id"] == "stu-1"
        assert "hash_form" not in json.dumps(body)
        assert "cache_key" not in json.dumps(body)
        assert "teacher_id" not in json.dumps(body)

        # Rapid repeat -> 429 rate limited
        r_rl = client.get(f"/v1/student-results/{raw_token}")
        assert r_rl.status_code == 429

        # After cooldown -> 200 and used_count == 2
        now_box[0] += 3.0
        r_get2 = client.get(f"/v1/student-results/{raw_token}")
        assert r_get2.status_code == 200

        # Admin listing shows hashes only, never raw token
        r_adm = client.get("/admin/result-links", headers={"X-Admin-Token": _ADMIN})
        assert r_adm.status_code == 200
        adm_json = r_adm.json()
        assert len(adm_json["tokens"]) == 1
        assert adm_json["tokens"][0]["used_count"] == 2
        assert raw_token not in json.dumps(adm_json)

        # Tampered token -> 404 generic message
        last = raw_token[-1]
        bad_token = raw_token[:-1] + ("A" if last != "A" else "B")
        r_tamper = client.get(f"/v1/student-results/{bad_token}")
        assert r_tamper.status_code == 404
        assert r_tamper.json()["detail"] == "invalid or expired token"

        # Revoke all links for submission
        r_rev = _signed_delete(client, t_a.secret, t_a.key_id, "/v1/students/sub-1/result-links", ts=int(now_box[0]))
        assert r_rev.status_code == 200
        assert r_rev.json()["revoked"] == 1

        # After revoke (and past cooldown) -> 404 same generic message
        now_box[0] += 3.0
        r_after_rev = client.get(f"/v1/student-results/{raw_token}")
        assert r_after_rev.status_code == 404
        assert r_after_rev.json()["detail"] == "invalid or expired token"
    finally:
        store.close()


def test_result_link_expiry_and_cleanup(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        t_a = store.create_tenant("t-a", "Tenant A", "k-a", "sec-a" * 8)
        q = _make_question("q1", "ex1", tenant_id="t-a")
        store.save_question("t-a", q)
        ns_sid = namespaced("t-a", "sub-exp")
        store.enqueue_checked(
            Submission(submission_id=ns_sid, student_id="stu-1", question_id="q1", answer="ans"),
            tenant_id="t-a",
            content_hash="h1",
        )
        store.save_grade(_make_grade(ns_sid))

        now_box = [1_700_000_000.0]
        app = create_app(
            store,
            tenant_auth=True,
            result_link_secret=_SECRET,
            clock=lambda: now_box[0],
        )
        client = TestClient(app)

        r_mint = _signed_post(client, t_a.secret, t_a.key_id, "/v1/students/sub-exp/result-link", {"ttl_seconds": 1}, ts=int(now_box[0]))
        assert r_mint.status_code == 200
        raw_token = r_mint.json()["token"]

        # Advance clock past TTL
        now_box[0] += 3.0
        r_exp = client.get(f"/v1/student-results/{raw_token}")
        assert r_exp.status_code == 404
        assert r_exp.json()["detail"] == "invalid or expired token"

        now_iso = datetime.fromtimestamp(now_box[0], timezone.utc).isoformat()
        deleted = store.cleanup_expired_student_result_tokens(now_iso)
        assert deleted == 1
        assert store.list_student_result_tokens() == []
    finally:
        store.close()


def test_result_link_missing_secret_returns_503(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        t_a = store.create_tenant("t-a", "Tenant A", "k-a", "sec-a" * 8)
        app = create_app(store, tenant_auth=True, result_link_secret=None)
        client = TestClient(app)

        r_mint = _signed_post(client, t_a.secret, t_a.key_id, "/v1/students/sub-1/result-link", {})
        assert r_mint.status_code == 503
        assert r_mint.json()["detail"] == "result link minting disabled"

        r_get = client.get("/v1/student-results/anything.token")
        assert r_get.status_code == 503
        assert r_get.json()["detail"] == "result link verification disabled"
    finally:
        store.close()


# ---------------------------------------------- per-exam daily token budget ----

def test_exam_daily_token_budget_blocks_auto_pauses_and_resumes(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        t_a = store.create_tenant("t-a", "Tenant A", "k-a", "sec-a" * 8)
        q = _make_question("q1", "ex-cap", tenant_id="t-a")
        store.save_question("t-a", q)
        store.upsert_exam_box(
            ExamBoxConfig(
                tenant_id="t-a",
                exam_id="ex-cap",
                batch_size=20,
                daily_token_budget=100,
                tokens_used_today=0,
            )
        )
        # 60 unique answers -> 3 batches of 20. At 50 tokens/call:
        # batch 1 (50) + batch 2 (50) = 100 -> batch 3 blocked!
        for i in range(60):
            ns_sid = namespaced("t-a", f"sub-{i:03d}")
            store.enqueue_checked(
                Submission(submission_id=ns_sid, student_id=f"s-{i}", question_id="q1", answer=f"unique answer {i}"),
                tenant_id="t-a",
                content_hash=f"h-{i}",
            )

        cli = _FixedTokenClient(tokens_per_call=50)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        stats = worker_mod.run_once(
            store,
            {"q1": q},
            lambda _q: cli,
            model="mock",
            provider="mock",
            batch_size=20,
            worker_id="w-budget",
        )
        assert cli.calls == 2
        assert store.get_exam_token_usage("t-a", "ex-cap", today) == 100
        assert stats.graded == 40
        assert store.count_pending("q1") == 20
        assert store.get_exam_box("t-a", "ex-cap").is_paused is True

        # Next POST /v1/submissions for that exam is rejected with exam_paused
        app = create_app(store, tenant_auth=True, admin_token=_ADMIN)
        client = TestClient(app)
        r_sub = _signed_post(
            client, t_a.secret, t_a.key_id, "/v1/submissions",
            {"submissions": [{"submission_id": "new-1", "student_id": "s-new", "question_id": "q1", "answer": "new ans"}]},
        )
        assert r_sub.status_code == 202
        assert r_sub.json()["rejected"][0]["reason"] == "exam_paused"

        # Operator resumes exam box
        r_resume = client.post(
            "/admin/pause",
            headers={"X-Admin-Token": _ADMIN},
            json={"scope": "exam", "tenant_id": "t-a", "exam_id": "ex-cap", "paused": False},
        )
        assert r_resume.status_code == 200
        assert store.get_exam_box("t-a", "ex-cap").is_paused is False

        # Submission accepted again
        r_sub2 = _signed_post(
            client, t_a.secret, t_a.key_id, "/v1/submissions",
            {"submissions": [{"submission_id": "new-2", "student_id": "s-new", "question_id": "q1", "answer": "new ans 2"}]},
        )
        assert r_sub2.status_code == 202
        assert r_sub2.json()["accepted"] == ["new-2"]
    finally:
        store.close()


def test_exam_budget_unlimited_and_two_exam_isolation(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        q_a = _make_question("qa", "ex-a", tenant_id="t-a")
        q_b = _make_question("qb", "ex-b", tenant_id="t-a")
        store.upsert_exam_box(ExamBoxConfig(tenant_id="t-a", exam_id="ex-a", daily_token_budget=50))
        store.upsert_exam_box(ExamBoxConfig(tenant_id="t-a", exam_id="ex-b", daily_token_budget=0))  # unlimited

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        # Pre-exhaust exam A
        store.add_exam_token_usage("t-a", "ex-a", today, 50)

        store.enqueue_checked(
            Submission(submission_id=namespaced("t-a", "sa-1"), student_id="s1", question_id="qa", answer="ans a"),
            tenant_id="t-a", content_hash="ha1",
        )
        store.enqueue_checked(
            Submission(submission_id=namespaced("t-a", "sb-1"), student_id="s1", question_id="qb", answer="ans b"),
            tenant_id="t-a", content_hash="hb1",
        )

        cli = _FixedTokenClient(tokens_per_call=40)
        worker_mod.run_once(
            store,
            {"qa": q_a, "qb": q_b},
            lambda _q: cli,
            model="mock",
            provider="mock",
            worker_id="w-iso",
        )
        assert store.get_status(namespaced("t-a", "sa-1")) == "pending"
        assert store.get_exam_box("t-a", "ex-a").is_paused is True
        assert store.get_status(namespaced("t-a", "sb-1")) == "auto"
        assert store.get_exam_box("t-a", "ex-b").is_paused is False
    finally:
        store.close()


def test_exam_budget_next_day_rollover(tmp_path, monkeypatch):
    store = _sqlite_store(tmp_path)
    try:
        q = _make_question("q1", "ex-roll", tenant_id="t-a")
        store.upsert_exam_box(ExamBoxConfig(tenant_id="t-a", exam_id="ex-roll", daily_token_budget=100))
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        store.add_exam_token_usage("t-a", "ex-roll", today, 100)

        tomorrow_dt = datetime.now(timezone.utc) + timedelta(days=1)
        tomorrow_str = tomorrow_dt.strftime("%Y-%m-%d")
        assert store.get_exam_token_usage("t-a", "ex-roll", tomorrow_str) == 0

        # Monkeypatch datetime in worker module so run_once sees tomorrow
        class _FakeDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return tomorrow_dt

        monkeypatch.setattr(worker_mod, "datetime", _FakeDatetime)
        store.enqueue_checked(
            Submission(submission_id=namespaced("t-a", "sr-1"), student_id="s1", question_id="q1", answer="ans tomorrow"),
            tenant_id="t-a", content_hash="hr1",
        )
        cli = _FixedTokenClient(tokens_per_call=30)
        stats = worker_mod.run_once(
            store, {"q1": q}, lambda _q: cli, model="mock", provider="mock", worker_id="w-roll",
        )
        assert stats.graded == 1
        assert store.get_exam_token_usage("t-a", "ex-roll", tomorrow_str) == 30
    finally:
        store.close()


def test_exam_budget_exceeded_subclass_vs_run_cap(tmp_path):
    assert issubclass(ExamBudgetExceeded, BudgetExceeded)
    store = _sqlite_store(tmp_path)
    try:
        q = _make_question("q1", "ex-run", tenant_id="t-a")
        store.enqueue_checked(
            Submission(submission_id=namespaced("t-a", "sr-run"), student_id="s1", question_id="q1", answer="ans"),
            tenant_id="t-a", content_hash="hrun",
        )
        exhausted_run_budget = Budget(10)
        exhausted_run_budget.record(10)
        with pytest.raises(BudgetExceeded) as exc_info:
            worker_mod.run_once(
                store, {"q1": q}, lambda _q: _FixedTokenClient(10),
                model="mock", provider="mock", budget=exhausted_run_budget,
            )
        assert not isinstance(exc_info.value, ExamBudgetExceeded)
    finally:
        store.close()


def test_admin_token_usage_get_and_reset(tmp_path):
    store = _sqlite_store(tmp_path)
    try:
        store.upsert_exam_box(ExamBoxConfig(tenant_id="t-a", exam_id="ex-1", daily_token_budget=500))
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        store.add_exam_token_usage("t-a", "ex-1", today, 275)

        app = create_app(store, admin_token=_ADMIN)
        client = TestClient(app)

        r = client.get("/admin/exam-boxes/t-a/ex-1/token-usage", headers={"X-Admin-Token": _ADMIN})
        assert r.status_code == 200
        assert r.json() == {
            "tenant_id": "t-a",
            "exam_id": "ex-1",
            "today": today,
            "used_today": 275,
            "daily_token_budget": 500,
        }

        r_reset = client.post("/admin/exam-boxes/t-a/ex-1/token-usage/reset", headers={"X-Admin-Token": _ADMIN})
        assert r_reset.status_code == 200
        assert r_reset.json()["used_today"] == 0
        assert store.get_exam_token_usage("t-a", "ex-1", today) == 0

        entries = store.list_audit_entries(action="token_usage.reset")
        assert len(entries) == 1
        assert entries[0]["tenant_id"] == "t-a"
        assert entries[0]["before"]["used_today"] == 275
        assert entries[0]["after"]["used_today"] == 0
    finally:
        store.close()
