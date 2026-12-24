"""Task 6A -- Admin plane API, audit log, pause switches, exam box configurator,
queue health, override monitoring, and provider health tests. SYNTHETIC data only.
"""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.config import Settings
from gapi.exam_box import ExamBoxConfig
from gapi.llm import LLMError, LLMReply
from gapi.overrides import apply_override
from gapi.pipeline import Paused
from gapi.schema import CALIBRATION_COUNT, CalibrationAnswer, Grade, Question, RubricItem, Submission
from gapi.store import InMemorySubmissionStore, open_store
from gapi.tenant_auth import sign
from gapi.worker import run_once

pytestmark = pytest.mark.synthetic

ADMIN_TOKEN = "test-admin-secret-token"
ADMIN_HEADERS = {"X-Admin-Token": ADMIN_TOKEN}


def _make_question(qid: str, exam_id: str, tenant_id: str = "t-a", rubric_version: str = "v1",
                   item_text: str = "point one") -> Question:
    return Question(
        question_id=qid,
        exam_id=exam_id,
        tenant_id=tenant_id,
        lang="en",
        text=f"Explain {qid}",
        rubric_version=rubric_version,
        items=[
            RubricItem(id="R1", points=2.0, text_ar=item_text, text_en=item_text),
        ],
        calibration=[
            CalibrationAnswer(answer=f"cal {i}", item_ids=["R1"] if i % 2 == 0 else [])
            for i in range(CALIBRATION_COUNT)
        ],
        profile="text",
        tolerance=0.0,
    )


def _signed_headers(secret: str, key_id: str, method: str, path: str, body: bytes = b"") -> dict:
    ts = int(time.time())
    sig = sign(secret, ts, method, path, "", body)
    return {
        "X-Gapi-Key": key_id,
        "X-Gapi-Timestamp": str(ts),
        "X-Gapi-Signature": sig,
        "Content-Type": "application/json",
    }


def _tenant_post(client: TestClient, secret: str, key_id: str, path: str, payload: dict):
    body = json.dumps(payload).encode("utf-8")
    return client.post(path, content=body, headers=_signed_headers(secret, key_id, "POST", path, body))


def _grade(sid: str, *, status: str = "auto", tier: int = 2, rubric_version: str = "v1") -> Grade:
    return Grade(
        submission_id=sid,
        item_ids=["R1"],
        score=2.0,
        max_score=2.0,
        reason="ok",
        tier=tier,
        status=status,
        flags=[],
        model="mock",
        provider="mock",
        prompt_version="p1",
        rubric_version=rubric_version,
    )


@pytest.fixture
def store():
    s = InMemorySubmissionStore()
    s.create_tenant("t-a", "Tenant A", "gk_a", "a" * 64)
    s.create_tenant("t-b", "Tenant B", "gk_b", "b" * 64)
    return s


@pytest.fixture
def client(store):
    return TestClient(create_app(store, tenant_auth=True, admin_token=ADMIN_TOKEN))


# --------------------------------------------------------------- admin auth ----

def test_admin_disabled_returns_503(store):
    c = TestClient(create_app(store, tenant_auth=True, admin_token=None))
    for path in ("/admin/exam-boxes", "/admin/pause", "/admin/queue/health",
                 "/admin/overrides", "/admin/audit", "/admin/providers/health"):
        r = c.get(path)
        assert r.status_code == 503
        assert r.json() == {"detail": "admin disabled"}


def test_admin_missing_token_returns_401(client):
    r = client.get("/admin/queue/health")
    assert r.status_code == 401
    assert r.json() == {"detail": "unauthorized"}


def test_admin_wrong_token_returns_401(client):
    r = client.get("/admin/queue/health", headers={"X-Admin-Token": "wrong-token"})
    assert r.status_code == 401
    assert r.json() == {"detail": "unauthorized"}


def test_admin_valid_token_returns_200(client):
    r = client.get("/admin/queue/health", headers=ADMIN_HEADERS)
    assert r.status_code == 200
    assert "pending_total" in r.json()


def test_tenant_hmac_rejected_on_admin_route(client):
    headers = _signed_headers("a" * 64, "gk_a", "GET", "/admin/queue/health")
    r = client.get("/admin/queue/health", headers=headers)
    assert r.status_code == 401
    assert r.json() == {"detail": "unauthorized"}


def test_settings_reads_admin_token():
    s = Settings.from_env({"GAPI_ADMIN_TOKEN": "super-secret"})
    assert s.admin_token == "super-secret"
    s2 = Settings.from_env({})
    assert s2.admin_token is None


# --------------------------------------------------------------- audit log ----

@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_audit_entry_roundtrip_and_filters(tmp_path, backend):
    s = InMemorySubmissionStore() if backend == "memory" else open_store(str(tmp_path / "audit.db"))
    try:
        id1 = s.append_audit_entry(
            actor="admin", action="pause.toggle", target_type="global",
            target_id="global", tenant_id=None, before={"paused": False}, after={"paused": True},
        )
        time.sleep(0.01)
        s.append_audit_entry(
            actor="tenant:t-a", action="exam_box.upsert_tenant", target_type="exam_box",
            target_id="t-a/EX1", tenant_id="t-a", after={"exam_id": "EX1"},
        )
        time.sleep(0.02)
        id3 = s.append_audit_entry(
            actor="tenant:t-b", action="question.upsert", target_type="question",
            target_id="t-b/Q1", tenant_id="t-b", after={"rubric_version": "v1"},
        )

        assert len(s.list_audit_entries()) == 3
        assert [e["id"] for e in s.list_audit_entries(action="pause.toggle")] == [id1]
        assert len(s.list_audit_entries(tenant_id="t-a")) == 1
        assert [e["id"] for e in s.list_audit_entries(target_type="question")] == [id3]
        since_ts = s.list_audit_entries(action="question.upsert")[0]["created_at"]
        assert [e["id"] for e in s.list_audit_entries(since=since_ts)] == [id3]
        assert len(s.list_audit_entries(after_id=id3)) == 2
    finally:
        s.close()


def test_inmemory_audit_log_capped_at_10000():
    s = InMemorySubmissionStore()
    for i in range(10_050):
        s.append_audit_entry(
            actor="admin", action="test", target_type="item", target_id=str(i),
        )
    entries = s.list_audit_entries(limit=10_050)
    assert len(entries) == 10_000
    assert entries[-1]["target_id"] == "50"
    assert entries[0]["target_id"] == "10049"


def test_audit_on_task4_exam_and_question_upserts(client, store):
    r_ex = _tenant_post(client, "a" * 64, "gk_a", "/v1/exams", {"exam_id": "EX1"})
    assert r_ex.status_code == 200
    ex_audits = store.list_audit_entries(action="exam_box.upsert_tenant")
    assert len(ex_audits) == 1
    assert ex_audits[0]["actor"] == "tenant:t-a"
    assert ex_audits[0]["target_id"] == "t-a/EX1"

    q1 = _make_question("Q1", "EX1", tenant_id="t-a", rubric_version="v1", item_text="alpha")
    r_q1 = _tenant_post(client, "a" * 64, "gk_a", "/v1/questions", q1.model_dump(mode="json"))
    assert r_q1.status_code == 200

    q2 = _make_question("Q1", "EX1", tenant_id="t-a", rubric_version="v2", item_text="beta")
    r_q2 = _tenant_post(client, "a" * 64, "gk_a", "/v1/questions", q2.model_dump(mode="json"))
    assert r_q2.status_code == 200

    q_audits = store.list_audit_entries(action="question.upsert")
    assert len(q_audits) == 2
    assert q_audits[0]["before"]["rubric_version"] == "v1"
    assert q_audits[0]["after"]["rubric_version"] == "v2"
    assert q_audits[0]["after"]["items_count"] == 1
    assert q_audits[1]["before"] is None
    assert q_audits[1]["after"]["rubric_version"] == "v1"


def test_audit_on_apply_override(store):
    q = _make_question("Q1", "EX1", tenant_id="t-a")
    store.save_question("t-a", q)
    res = apply_override(
        store, None, q, hash_form="h1", item_ids=["R1"],
        teacher_id="teacher-1", reason="rubric clarification",
        model="mock", provider="mock", prompt_version="p1",
        trigger_backfill=False,
    )
    entries = store.list_audit_entries(action="override.apply")
    assert len(entries) == 1
    assert entries[0]["actor"] == "tenant:t-a"
    assert entries[0]["target_id"] == str(res.override_id)
    assert entries[0]["after"]["new_item_ids"] == ["R1"]
    assert "teacher-1" in entries[0]["notes"]


# ------------------------------------------------------------ pause switches ----

def test_global_pause_api_and_worker(client, store):
    r = client.post("/admin/pause", json={"scope": "global", "paused": True}, headers=ADMIN_HEADERS)
    assert r.status_code == 200
    assert client.get("/admin/pause", headers=ADMIN_HEADERS).json()["global"] is True

    audits = store.list_audit_entries(action="pause.toggle")
    assert len(audits) == 1 and audits[0]["target_type"] == "global" and audits[0]["target_id"] == "global"

    sub_payload = {"submissions": [{"submission_id": "s1", "student_id": "st1",
                                    "question_id": "Q1", "answer": "ans"}]}
    r_sub = _tenant_post(client, "a" * 64, "gk_a", "/v1/submissions", sub_payload)
    assert r_sub.status_code == 503
    assert r_sub.json() == {"detail": "global pause"}

    q = _make_question("Q1", "EX1", tenant_id="t-a")
    with pytest.raises(Paused):
        run_once(store, {"Q1": q}, lambda _q: None, model="mock", provider="mock")

    r_un = client.post("/admin/pause", json={"scope": "global", "paused": False}, headers=ADMIN_HEADERS)
    assert r_un.status_code == 200
    assert client.get("/admin/pause", headers=ADMIN_HEADERS).json()["global"] is False


def test_exam_box_pause_ingest_and_worker(client, store):
    store.upsert_exam_box(ExamBoxConfig(exam_id="EX1", tenant_id="t-a"))
    store.upsert_exam_box(ExamBoxConfig(exam_id="EX2", tenant_id="t-a"))
    q1 = _make_question("Q1", "EX1", tenant_id="t-a")
    q2 = _make_question("Q2", "EX2", tenant_id="t-a")
    store.save_question("t-a", q1)
    store.save_question("t-a", q2)

    r = client.post(
        "/admin/pause",
        json={"scope": "exam", "tenant_id": "t-a", "exam_id": "EX1", "paused": True},
        headers=ADMIN_HEADERS,
    )
    assert r.status_code == 200
    pause_state = client.get("/admin/pause", headers=ADMIN_HEADERS).json()
    assert pause_state["exam_boxes"] == [{"tenant_id": "t-a", "exam_id": "EX1"}]

    payload = {"submissions": [
        {"submission_id": "s1", "student_id": "st1", "question_id": "Q1", "answer": "a"},
        {"submission_id": "s2", "student_id": "st2", "question_id": "Q2", "answer": "b"},
    ]}
    r_sub = _tenant_post(client, "a" * 64, "gk_a", "/v1/submissions", payload)
    assert r_sub.status_code == 202
    body = r_sub.json()
    assert body["accepted"] == ["s2"]
    assert body["rejected"] == [{"submission_id": "s1", "reason": "exam_paused"}]

    # Also enqueue a pending submission for Q1 directly to test worker skipping
    store.enqueue_checked(
        Submission(submission_id="t-a/s_old", student_id="st1", question_id="Q1", answer="old"),
        tenant_id="t-a", content_hash="ch_old",
    )

    class FakeClient:
        def complete(self, payload):
            return LLMReply(text="1|R1\n", model="mock", provider="mock", usage=None)

    stats = run_once(
        store, {"Q1": q1, "Q2": q2}, lambda _q: FakeClient(),
        model="mock", provider="mock",
    )
    assert stats.graded == 1
    assert store.get_status("t-a/s_old") == "pending"
    assert store.get_status("t-a/s2") in ("auto", "review")


def test_tenant_pause_and_pause_file_preserved(tmp_path, store):
    pf = tmp_path / "PAUSE"
    c = TestClient(create_app(store, tenant_auth=True, admin_token=ADMIN_TOKEN, pause_file=str(pf)))

    r = c.post("/admin/pause", json={"scope": "tenant", "tenant_id": "t-a", "paused": True}, headers=ADMIN_HEADERS)
    assert r.status_code == 200
    assert c.get("/admin/pause", headers=ADMIN_HEADERS).json()["tenants"] == ["t-a"]

    payload = {"submissions": [{"submission_id": "s1", "student_id": "st1",
                                "question_id": "Q1", "answer": "a"}]}
    r_sub = _tenant_post(c, "a" * 64, "gk_a", "/v1/submissions", payload)
    assert r_sub.status_code == 403
    assert r_sub.json() == {"detail": "tenant paused"}

    pf.write_text("stop")
    r_file = _tenant_post(c, "a" * 64, "gk_a", "/v1/submissions", payload)
    assert r_file.status_code == 503


# ----------------------------------------------------- exam box configurator ----

def test_admin_exam_box_crud_and_audit(client, store):
    r1 = client.put(
        "/admin/exam-boxes/t-a/EX1",
        json={"batch_size": 25, "tenant_id": "EVIL", "exam_id": "EVIL"},
        headers=ADMIN_HEADERS,
    )
    assert r1.status_code == 200
    assert r1.json()["tenant_id"] == "t-a"
    assert r1.json()["exam_id"] == "EX1"
    assert r1.json()["batch_size"] == 25

    r2 = client.put("/admin/exam-boxes/t-b/EX2", json={"batch_size": 30}, headers=ADMIN_HEADERS)
    assert r2.status_code == 200

    all_boxes = client.get("/admin/exam-boxes", headers=ADMIN_HEADERS).json()["exam_boxes"]
    assert {(b["tenant_id"], b["exam_id"]) for b in all_boxes} == {("t-a", "EX1"), ("t-b", "EX2")}
    filtered = client.get("/admin/exam-boxes?tenant_id=t-a", headers=ADMIN_HEADERS).json()["exam_boxes"]
    assert len(filtered) == 1 and filtered[0]["exam_id"] == "EX1"

    r_upd = client.put("/admin/exam-boxes/t-a/EX1", json={"batch_size": 40}, headers=ADMIN_HEADERS)
    assert r_upd.status_code == 200
    audits = store.list_audit_entries(action="exam_box.upsert_admin", tenant_id="t-a")
    assert audits[0]["before"]["batch_size"] == 25
    assert audits[0]["after"]["batch_size"] == 40

    r_del = client.delete("/admin/exam-boxes/t-a/EX1", headers=ADMIN_HEADERS)
    assert r_del.status_code == 200
    assert client.get("/admin/exam-boxes/t-a/EX1", headers=ADMIN_HEADERS).status_code == 404
    assert client.delete("/admin/exam-boxes/t-a/EX1", headers=ADMIN_HEADERS).status_code == 404
    assert len(store.list_audit_entries(action="exam_box.delete_admin")) == 1


# ------------------------------------------------------------ queue health ----

@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_queue_health_summary(tmp_path, backend):
    s = InMemorySubmissionStore() if backend == "memory" else open_store(str(tmp_path / "qh.db"))
    try:
        c = TestClient(create_app(s, tenant_auth=True, admin_token=ADMIN_TOKEN))
        empty = c.get("/admin/queue/health", headers=ADMIN_HEADERS).json()
        assert empty["pending_total"] == 0
        assert empty["p95_latency_seconds_1h"] is None

        # Seed 10 submissions across 2 tenants (t-a, t-b) and 2 questions (Q1, Q2)
        rows = [
            ("t-a/s1", "t-a", "Q1"), ("t-a/s2", "t-a", "Q1"), ("t-a/s3", "t-a", "Q1"),
            ("t-a/s4", "t-a", "Q2"), ("t-a/s5", "t-a", "Q2"),
            ("t-b/s6", "t-b", "Q1"), ("t-b/s7", "t-b", "Q1"),
            ("t-b/s8", "t-b", "Q2"), ("t-b/s9", "t-b", "Q2"), ("t-b/s10", "t-b", "Q2"),
        ]
        for sid, tid, qid in rows:
            s.enqueue_checked(
                Submission(submission_id=sid, student_id="st", question_id=qid, answer="a"),
                tenant_id=tid, content_hash=f"ch-{sid}",
            )

        # Grade 6 (5 auto, 1 review); leave 4 pending: 3 Q1 (t-a: s3, t-b: s6, s7), 1 Q2 (t-b: s10)
        s.save_grade(_grade("t-a/s1", status="auto", tier=0))
        s.save_grade(_grade("t-a/s2", status="auto", tier=1))
        s.save_grade(_grade("t-a/s4", status="auto", tier=2))
        s.save_grade(_grade("t-a/s5", status="auto", tier=2))
        s.save_grade(_grade("t-b/s8", status="auto", tier=3))
        s.save_grade(_grade("t-b/s9", status="review", tier=2))

        h = c.get("/admin/queue/health", headers=ADMIN_HEADERS).json()
        assert h["pending_total"] == 4
        assert h["graded_total"] == 6
        assert h["review_total"] == 1
        assert h["graded_by_tier"] == {"0": 1, "1": 1, "2": 3, "3": 1}
        assert h["pending_by_question"] == [
            {"question_id": "Q1", "count": 3},
            {"question_id": "Q2", "count": 1},
        ]
        assert h["pending_by_tenant"] == [
            {"tenant_id": "t-b", "count": 3},
            {"tenant_id": "t-a", "count": 1},
        ]
        assert isinstance(h["submissions_per_sec_1m"], float)
        assert h["submissions_per_sec_1m"] >= 0.0
        assert h["p95_latency_seconds_1h"] is None or isinstance(h["p95_latency_seconds_1h"], float)
    finally:
        s.close()


# ------------------------------------------------------ override monitoring ----

def test_admin_overrides_list_and_backfill(client, store):
    q = _make_question("Q1", "EX1", tenant_id="t-a")
    store.save_question("t-a", q)
    store.enqueue_checked(
        Submission(submission_id="t-a/sub1", student_id="st1", question_id="Q1", answer="ans"),
        tenant_id="t-a", content_hash="ch1",
    )
    store.set_submission_hash_form("t-a/sub1", "hf-1")
    store.save_grade(_grade("t-a/sub1", status="auto", tier=2, rubric_version="v1"))

    res = apply_override(
        store, None, q, hash_form="hf-1", item_ids=["R1"],
        teacher_id="t1", reason="fix", model="mock", provider="mock",
        prompt_version="p1", trigger_backfill=False,
    )

    r_list = client.get("/admin/overrides?tenant_id=t-a&status=pending", headers=ADMIN_HEADERS)
    assert r_list.status_code == 200
    ovs = r_list.json()["overrides"]
    assert len(ovs) == 1
    assert ovs[0]["override_id"] == res.override_id
    assert ovs[0]["backfill_status"] == "pending"
    assert ovs[0]["backfill_progress"] == 0

    r_bf = client.post(f"/admin/overrides/{res.override_id}/backfill", headers=ADMIN_HEADERS)
    assert r_bf.status_code == 200
    bf = r_bf.json()
    assert bf["backfill_status"] == "completed"
    assert bf["backfill_total"] == 1

    audits = store.list_audit_entries(action="override.backfill_triggered")
    assert len(audits) == 1
    assert audits[0]["target_id"] == str(res.override_id)


# ---------------------------------------------------------- provider health ----

def test_provider_health_updated_on_canary_fail_and_success(client, store):
    q = _make_question("Q1", "EX1", tenant_id="t-a")
    store.save_question("t-a", q)
    store.enqueue_checked(
        Submission(submission_id="t-a/s1", student_id="st1", question_id="Q1", answer="ans"),
        tenant_id="t-a", content_hash="ch1",
    )

    class AlwaysFailClient:
        def complete(self, payload):
            raise LLMError("upstream 503")

    stats_fail = run_once(
        store, {"Q1": q}, lambda _q: AlwaysFailClient(),
        model="mock", provider="together", breaker_fails=1,
    )
    assert stats_fail.outage is True

    providers = client.get("/admin/providers/health", headers=ADMIN_HEADERS).json()["providers"]
    assert len(providers) == 1
    assert providers[0]["provider"] == "together"
    assert providers[0]["breaker_state"] == "open"
    assert providers[0]["consecutive_failures"] >= 1
    assert providers[0]["last_error_message"]

    class RecoverAfterFirstFailClient:
        def __init__(self):
            self.calls = 0

        def complete(self, payload):
            self.calls += 1
            if self.calls == 1:
                raise LLMError("transient blip")
            return LLMReply(text="1|R1\n", model="mock", provider="together", usage=None)

    stats_ok = run_once(
        store, {"Q1": q}, lambda _q: RecoverAfterFirstFailClient(),
        model="mock", provider="together", breaker_fails=1,
    )
    assert stats_ok.outage is False

    providers2 = client.get("/admin/providers/health", headers=ADMIN_HEADERS).json()["providers"]
    assert providers2[0]["provider"] == "together"
    assert providers2[0]["breaker_state"] == "closed"
    assert providers2[0]["consecutive_failures"] == 0


def test_sqlite_migration_11_creates_tables(tmp_path):
    s = open_store(str(tmp_path / "m11.db"))
    try:
        tables = {
            r[0] for r in s.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"system_state", "admin_audit_log", "provider_health"} <= tables
        assert s.is_global_paused() is False
        assert s.get_system_state("global_paused") == "false"
        s.set_global_paused(True)
        assert s.is_global_paused() is True
    finally:
        s.close()
