"""Task 6B -- Teacher plane: rollups, score distribution, tier-3 review queue,
and teacher override endpoint tests. SYNTHETIC data only.
"""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.exam_box import ExamBoxConfig
from gapi.schema import CALIBRATION_COUNT, CalibrationAnswer, Grade, Question, RubricItem, Submission
from gapi.store import FAILED_FLAGS, InMemorySubmissionStore, open_cache, open_store
from gapi.tenant_auth import sign

pytestmark = pytest.mark.synthetic


def _make_question(qid: str, exam_id: str, tenant_id: str = "t-a", rubric_version: str = "v1") -> Question:
    return Question(
        question_id=qid,
        exam_id=exam_id,
        tenant_id=tenant_id,
        lang="en",
        text=f"Explain {qid}",
        rubric_version=rubric_version,
        items=[
            RubricItem(id="R1", points=1.0, text_ar="نقطة 1", text_en="point 1"),
            RubricItem(id="R2", points=1.0, text_ar="نقطة 2", text_en="point 2"),
        ],
        calibration=[
            CalibrationAnswer(answer=f"cal {i}", item_ids=["R1"] if i % 2 == 0 else [])
            for i in range(CALIBRATION_COUNT)
        ],
        profile="text",
        tolerance=0.0,
    )


def _signed_headers(secret: str, key_id: str, method: str, path: str, query: str = "", body: bytes = b"") -> dict:
    ts = int(time.time())
    sig = sign(secret, ts, method, path, query, body)
    return {
        "X-Gapi-Key": key_id,
        "X-Gapi-Timestamp": str(ts),
        "X-Gapi-Signature": sig,
        "Content-Type": "application/json",
    }


def _get(client: TestClient, secret: str, key_id: str, path: str, query: str = ""):
    url = f"{path}?{query}" if query else path
    return client.get(url, headers=_signed_headers(secret, key_id, "GET", path, query))


def _post(client: TestClient, secret: str, key_id: str, path: str, payload: dict):
    body = json.dumps(payload).encode("utf-8")
    return client.post(path, content=body, headers=_signed_headers(secret, key_id, "POST", path, "", body))


def _grade(
    sid: str,
    *,
    status: str = "auto",
    tier: int = 2,
    score: float = 1.0,
    max_score: float = 2.0,
    flags: list[str] | None = None,
    model: str = "m",
    provider: str = "p",
    prompt_version: str = "v1",
    rubric_version: str = "v1",
    item_ids: list[str] | None = None,
) -> Grade:
    return Grade(
        submission_id=sid,
        item_ids=item_ids if item_ids is not None else (["R1"] if score == 1.0 else ["R1", "R2"] if score == 2.0 else []),
        score=score,
        max_score=max_score,
        reason="synthetic",
        tier=tier,
        status=status,
        flags=list(flags or []),
        model=model,
        provider=provider,
        prompt_version=prompt_version,
        rubric_version=rubric_version,
    )


def _seed_sub(store, tenant_id: str, client_id: str, qid: str, answer: str = "ans", hash_form: str | None = None):
    sid = f"{tenant_id}/{client_id}"
    store.enqueue_checked(
        Submission(submission_id=sid, student_id=f"st-{client_id}", question_id=qid, answer=answer),
        tenant_id=tenant_id,
        content_hash=f"ch-{sid}",
    )
    if hash_form is not None:
        store.set_submission_hash_form(sid, hash_form)
    return sid


@pytest.fixture
def store():
    s = InMemorySubmissionStore()
    s.create_tenant("t-a", "Tenant A", "gk_a", "a" * 64)
    s.create_tenant("t-b", "Tenant B", "gk_b", "b" * 64)
    return s


@pytest.fixture
def client(store):
    return TestClient(create_app(store, tenant_auth=True))


# ------------------------------------------------------------------ rollups ----

@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_rollups_mixed_statuses_and_filters(tmp_path, backend):
    s = InMemorySubmissionStore() if backend == "memory" else open_store(str(tmp_path / "rollups.db"))
    try:
        s.create_tenant("t-a", "Tenant A", "gk_a", "a" * 64)
        s.create_tenant("t-b", "Tenant B", "gk_b", "b" * 64)
        s.save_question("t-a", _make_question("Q1", "EX1", tenant_id="t-a"))
        s.save_question("t-a", _make_question("Q2", "EX2", tenant_id="t-a"))
        s.save_question("t-b", _make_question("Q1", "EX1", tenant_id="t-b"))
        c = TestClient(create_app(s, tenant_auth=True))

        # Empty tenant B
        empty = _get(c, "b" * 64, "gk_b", "/v1/rollups").json()
        assert empty == {
            "total_submissions": 0, "queued": 0, "graded": 0,
            "in_review": 0, "failed": 0, "by_question": [],
        }

        # Seed 20 submissions for tenant A across Q1 (12) and Q2 (8):
        # 10 auto, 5 review (3 llm_error, 2 low_confidence), 5 pending
        for i in range(6):
            sid = _seed_sub(s, "t-a", f"a1-{i}", "Q1")
            s.save_grade(_grade(sid, status="auto", score=float(i % 3)))
        for i in range(4):
            sid = _seed_sub(s, "t-a", f"a2-{i}", "Q2")
            s.save_grade(_grade(sid, status="auto", score=2.0))

        for i in range(3):
            sid = _seed_sub(s, "t-a", f"r1-{i}", "Q1")
            s.save_grade(_grade(sid, status="review", tier=3, flags=["llm_error"]))
        for i in range(2):
            sid = _seed_sub(s, "t-a", f"r2-{i}", "Q2")
            s.save_grade(_grade(sid, status="review", tier=3, flags=["low_confidence"]))

        for i in range(3):
            _seed_sub(s, "t-a", f"p1-{i}", "Q1")
        for i in range(2):
            _seed_sub(s, "t-a", f"p2-{i}", "Q2")

        # Noise for tenant B
        sid_b = _seed_sub(s, "t-b", "b-1", "Q1")
        s.save_grade(_grade(sid_b, status="auto", score=1.0))

        res = _get(c, "a" * 64, "gk_a", "/v1/rollups").json()
        assert res["total_submissions"] == 20
        assert res["queued"] == 5
        assert res["graded"] == 10
        assert res["in_review"] == 5
        assert res["failed"] == 3
        assert len(res["by_question"]) == 2
        assert [row["question_id"] for row in res["by_question"]] == ["Q1", "Q2"]

        q1 = _get(c, "a" * 64, "gk_a", "/v1/rollups", "question_id=Q1").json()
        assert q1["total_submissions"] == 12
        assert q1["graded"] == 6
        assert q1["in_review"] == 3
        assert q1["failed"] == 3
        assert q1["queued"] == 3

        ex1 = _get(c, "a" * 64, "gk_a", "/v1/rollups", "exam_id=EX1").json()
        assert ex1["total_submissions"] == 12
        assert ex1["by_question"][0]["exam_id"] == "EX1"

        # Unregistered exam_id returns zeros
        ex_none = _get(c, "a" * 64, "gk_a", "/v1/rollups", "exam_id=NO_SUCH").json()
        assert ex_none["total_submissions"] == 0 and ex_none["by_question"] == []

        # Tenant B isolation
        rb = _get(c, "b" * 64, "gk_b", "/v1/rollups").json()
        assert rb["total_submissions"] == 1 and rb["graded"] == 1

        # Distributions
        dist10 = _get(c, "a" * 64, "gk_a", "/v1/rollups/distribution", "question_id=Q1").json()
        assert dist10["question_id"] == "Q1"
        assert len(dist10["buckets"]) == 10
        assert sum(b["count"] for b in dist10["buckets"]) == 9  # 6 auto + 3 review grades for Q1

        dist20 = _get(c, "a" * 64, "gk_a", "/v1/rollups/distribution", "question_id=Q1&buckets=20").json()
        assert len(dist20["buckets"]) == 20
        assert sum(b["count"] for b in dist20["buckets"]) == 9

        # score == max_score lands in last bucket
        assert dist10["buckets"][-1]["count"] >= 1

        # Missing question_id -> 400
        assert _get(c, "a" * 64, "gk_a", "/v1/rollups/distribution").status_code == 400

        # Confirm FAILED_FLAGS is exported
        assert "llm_error" in FAILED_FLAGS
    finally:
        s.close()


# ------------------------------------------------------------- review queue ----

@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_review_queue_filtering_pagination_and_isolation(tmp_path, backend):
    s = InMemorySubmissionStore() if backend == "memory" else open_store(str(tmp_path / "rq.db"))
    try:
        s.create_tenant("t-a", "Tenant A", "gk_a", "a" * 64)
        s.create_tenant("t-b", "Tenant B", "gk_b", "b" * 64)
        s.save_question("t-a", _make_question("Q1", "EX1", tenant_id="t-a"))
        s.save_question("t-a", _make_question("Q2", "EX2", tenant_id="t-a"))
        c = TestClient(create_app(s, tenant_auth=True))

        for cid, qid in (("s1", "Q1"), ("s2", "Q1"), ("s3", "Q2")):
            sid = _seed_sub(s, "t-a", cid, qid, hash_form=f"hf-{cid}")
            s.save_grade(_grade(sid, status="review", tier=3, flags=["low_confidence"]))
        for cid in ("b1", "b2"):
            sid = _seed_sub(s, "t-b", cid, "Q1", hash_form=f"hf-{cid}")
            s.save_grade(_grade(sid, status="review", tier=3, flags=["low_confidence"]))

        r_all = _get(c, "a" * 64, "gk_a", "/v1/review-queue").json()
        assert len(r_all["items"]) == 3
        assert r_all["has_more"] is False
        assert r_all["next_cursor"] is None

        r_q1 = _get(c, "a" * 64, "gk_a", "/v1/review-queue", "question_id=Q1").json()
        assert len(r_q1["items"]) == 2

        # Pagination: limit=2
        p1 = _get(c, "a" * 64, "gk_a", "/v1/review-queue", "limit=2").json()
        assert len(p1["items"]) == 2
        assert p1["has_more"] is True
        assert p1["next_cursor"] is not None

        p2 = _get(c, "a" * 64, "gk_a", "/v1/review-queue", f"limit=2&cursor={p1['next_cursor']}").json()
        assert len(p2["items"]) == 1
        assert p2["has_more"] is False
        ids1 = {x["submission_id"] for x in p1["items"]}
        ids2 = {x["submission_id"] for x in p2["items"]}
        assert ids1.isdisjoint(ids2)
        assert min(ids2) > max(ids1)

        # Single item lookup + cross-tenant 404
        one = _get(c, "a" * 64, "gk_a", "/v1/review-queue/s1")
        assert one.status_code == 200
        assert one.json()["submission_id"] == "t-a/s1"
        assert one.json()["grade"] is not None
        assert _get(c, "a" * 64, "gk_a", "/v1/review-queue/b1").status_code == 404

        # Malformed cursor -> 400
        assert _get(c, "a" * 64, "gk_a", "/v1/review-queue", "cursor=!!!not-base64!!!").status_code == 400
    finally:
        s.close()


# --------------------------------------------------------- teacher override ----

def test_teacher_override_updates_grade_cache_audit_and_backfills(client, store):
    q = _make_question("Q1", "EX1", tenant_id="t-a")
    store.save_question("t-a", q)
    store.upsert_exam_box(ExamBoxConfig(exam_id="EX1", tenant_id="t-a", model_slug="m", provider_primary="p"))

    sids = []
    for i in range(4):
        sid = _seed_sub(store, "t-a", f"ov{i}", "Q1", hash_form="hf1")
        store.save_grade(_grade(sid, status="review", tier=3, score=0.0, flags=["low_confidence"]))
        sids.append(sid)

    r = _post(client, "a" * 64, "gk_a", "/v1/review-queue/ov0/override",
              {"item_ids": ["R1"], "reason": "manual"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["backfill_status"] == "completed"
    assert body["backfill_total"] == 4
    assert body["grade"]["item_ids"] == ["R1"]
    assert body["grade"]["status"] == "auto"
    assert "teacher_override" in body["grade"]["flags"]
    assert body["grade"]["tier"] == 0

    for sid in sids:
        g = store.get_grade(sid)
        assert g.item_ids == ["R1"]
        assert g.score == 1.0
        assert "teacher_override" in g.flags
        assert g.tier == 0

    ov = store.get_override(body["override_id"])
    assert ov["backfill_progress"] == 4
    assert ov["backfill_status"] == "completed"

    audits = store.list_audit_entries(action="override.apply")
    assert len(audits) == 1
    assert audits[0]["actor"] == "tenant:t-a"

    # Cross-tenant override -> 404
    assert _post(client, "b" * 64, "gk_b", "/v1/review-queue/ov0/override",
                 {"item_ids": ["R1"], "reason": "sneak"}).status_code == 404

    # Unknown item_ids -> 400
    assert _post(client, "a" * 64, "gk_a", "/v1/review-queue/ov0/override",
                 {"item_ids": ["NOPE"], "reason": "bad"}).status_code == 400


def test_teacher_override_sqlite_cache_updated(tmp_path):
    s = open_store(str(tmp_path / "ov_cache.db"))
    try:
        s.create_tenant("t-a", "Tenant A", "gk_a", "a" * 64)
        q = _make_question("Q1", "EX1", tenant_id="t-a")
        s.save_question("t-a", q)
        s.upsert_exam_box(ExamBoxConfig(exam_id="EX1", tenant_id="t-a", model_slug="m", provider_primary="p"))
        sid = _seed_sub(s, "t-a", "c1", "Q1", hash_form="hf1")
        s.save_grade(_grade(sid, status="review", tier=3, score=0.0, flags=["low_confidence"]))

        c = TestClient(create_app(s, tenant_auth=True))
        r = _post(c, "a" * 64, "gk_a", "/v1/review-queue/c1/override",
                  {"item_ids": ["R1"], "reason": "manual"})
        assert r.status_code == 200, r.text
        cache = open_cache(s)
        cached = cache.get(r.json()["cache_key"], "hf1")
        assert cached is not None
        assert cached.item_ids == ["R1"]
        assert "teacher_override" in cached.flags
    finally:
        s.close()


def test_teacher_override_null_hash_form_409_and_missing_question_404(client, store):
    q = _make_question("Q1", "EX1", tenant_id="t-a")
    store.save_question("t-a", q)
    _seed_sub(store, "t-a", "legacy", "Q1", hash_form=None)

    r_409 = _post(client, "a" * 64, "gk_a", "/v1/review-queue/legacy/override",
                  {"item_ids": ["R1"], "reason": "manual"})
    assert r_409.status_code == 409
    assert "hash_form" in r_409.json()["detail"]

    _seed_sub(store, "t-a", "unreg", "Q_UNREG", hash_form="hf-unreg")
    r_404 = _post(client, "a" * 64, "gk_a", "/v1/review-queue/unreg/override",
                  {"item_ids": ["R1"], "reason": "manual"})
    assert r_404.status_code == 404


def test_teacher_override_without_existing_grade_uses_exam_box_or_env(tmp_path):
    s = open_store(str(tmp_path / "no_grade.db"))
    try:
        s.create_tenant("t-a", "Tenant A", "gk_a", "a" * 64)
        q = _make_question("Q1", "EX1", tenant_id="t-a")
        s.save_question("t-a", q)
        s.upsert_exam_box(ExamBoxConfig(exam_id="EX1", tenant_id="t-a", model_slug="m-eb", provider_primary="p-eb"))
        _seed_sub(s, "t-a", "nog", "Q1", hash_form="hf-nog")

        c = TestClient(create_app(s, tenant_auth=True))
        r = _post(c, "a" * 64, "gk_a", "/v1/review-queue/nog/override",
                  {"item_ids": ["R1"], "reason": "first grade"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["cache_updated"] is True
        assert open_cache(s).get(body["cache_key"], "hf-nog") is not None
        assert len(s.list_audit_entries(action="override.apply")) == 1
    finally:
        s.close()


def test_teacher_routes_require_auth(client):
    assert client.get("/v1/rollups").status_code == 401
    assert client.get("/v1/rollups/distribution?question_id=Q1").status_code == 401
    assert client.get("/v1/review-queue").status_code == 401
    assert client.get("/v1/review-queue/s1").status_code == 401
    assert client.post("/v1/review-queue/s1/override", json={"item_ids": ["R1"], "reason": "x"}).status_code == 401
