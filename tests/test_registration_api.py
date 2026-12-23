"""Task 4 — registration APIs tests."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.llm import MockClient
from gapi.pipeline import Pipeline
from gapi.registration import (
    RubricVersionRequired,
    load_questions_from_store,
    register_question,
    replace_calibration,
)
from gapi.schema import Question, Submission
from gapi.store import InMemorySubmissionStore
from gapi.tenant_auth import sign


def _sign(tenant, method: str, path: str, body: bytes, query: str = "", ts: int | None = None):
    if ts is None:
        ts = int(time.time())
    sig = sign(tenant.secret, ts, method, path, query, body)
    return {
        "X-GAPI-Key": tenant.key_id,
        "X-GAPI-Timestamp": str(ts),
        "X-GAPI-Signature": sig,
        "Content-Type": "application/json",
    }


def _make_question(
    question_id: str,
    exam_id: str,
    *,
    rubric_version: str = "v1",
    items=None,
    n_cal: int = 25,
):
    if items is None:
        items = [
            {"id": "R1", "text_ar": "نقطة 1", "text_en": "Point 1", "points": 3.0, "polarity": "add"},
            {"id": "R2", "text_ar": "نقطة 2", "text_en": "Point 2", "points": 2.0, "polarity": "add"},
        ]
    cal = [{"answer": f"cal answer {i}", "item_ids": []} for i in range(n_cal)]
    return {
        "exam_id": exam_id,
        "question_id": question_id,
        "subject": "physics",
        "lang": "en",
        "text": "State Newton's second law.",
        "rubric_version": rubric_version,
        "items": items,
        "calibration": cal,
        "profile": "text",
        "tolerance": 0.0,
    }


def _setup_app():
    store = InMemorySubmissionStore()
    tenant = store.create_tenant("t-a", "Tenant A", "key-a", "secret-a-" + "x" * 56)
    app = create_app(store, tenant_auth=True)
    client = TestClient(app)
    return store, tenant, app, client


def _post_json(client, tenant, path, payload):
    body = json.dumps(payload).encode("utf-8")
    return client.post(path, content=body, headers=_sign(tenant, "POST", path, body))


def _get(client, tenant, path):
    return client.get(path, headers=_sign(tenant, "GET", path, b""))


def _patch_json(client, tenant, path, payload):
    body = json.dumps(payload).encode("utf-8")
    return client.patch(path, content=body, headers=_sign(tenant, "PATCH", path, body))


def test_e2e_register_then_submit_then_grade(monkeypatch):
    import gapi.rubric
    def _boom(*a, **kw):
        raise AssertionError("load_questions must not be called")
    monkeypatch.setattr(gapi.rubric, "load_questions", _boom)
    monkeypatch.setattr(gapi.rubric, "load_question", _boom)

    store, tenant, app, client = _setup_app()

    r = _post_json(client, tenant, "/v1/exams", {
        "exam_id": "EX1",
        "provider_primary": "mock",
        "model_slug": "mock",
        "rubric_version": "v1",
        "batch_size": 20,
    })
    assert r.status_code == 200, r.text

    q_payload = _make_question("Q1", "EX1")
    r = _post_json(client, tenant, "/v1/questions", q_payload)
    assert r.status_code == 200, r.text

    stored_q = store.get_question("t-a", "Q1")
    assert stored_q is not None
    assert stored_q.question_id == "Q1"

    r = _post_json(client, tenant, "/v1/submissions", {
        "submissions": [{
            "submission_id": "s-1",
            "student_id": "st-1",
            "question_id": "Q1",
            "answer": "F = ma",
        }]
    })
    assert r.status_code == 202, r.text
    body = r.json()
    assert "s-1" in body["accepted"], body

    sub = Submission(
        submission_id="t-a/s-1",
        student_id="st-1",
        question_id="Q1",
        answer="F = ma",
    )
    pipe = Pipeline(stored_q, MockClient(mode="dash"), model="mock", provider="mock")
    grades = pipe.grade([sub])
    assert len(grades) == 1
    store.save_grade(grades[0])

    r = _get(client, tenant, "/v1/grades/s-1")
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["submission_id"] == "s-1"
    assert g["max_score"] == pytest.approx(5.0)


def test_tenant_isolation_exam_box():
    store = InMemorySubmissionStore()
    ta = store.create_tenant("t-a", "A", "key-a", "secret-a-" + "x" * 56)
    tb = store.create_tenant("t-b", "B", "key-b", "secret-b-" + "y" * 56)
    app = create_app(store, tenant_auth=True)
    client = TestClient(app)

    r = _post_json(client, ta, "/v1/exams", {"exam_id": "EX1"})
    assert r.status_code == 200, r.text

    r = _get(client, tb, "/v1/exams/EX1")
    assert r.status_code == 404

    r = _patch_json(client, tb, "/v1/exams/EX1", {"batch_size": 30})
    assert r.status_code == 404

    r = _get(client, ta, "/v1/exams/EX1")
    assert r.status_code == 200


def test_tenant_isolation_question():
    store = InMemorySubmissionStore()
    ta = store.create_tenant("t-a", "A", "key-a", "secret-a-" + "x" * 56)
    tb = store.create_tenant("t-b", "B", "key-b", "secret-b-" + "y" * 56)
    app = create_app(store, tenant_auth=True)
    client = TestClient(app)

    r = _post_json(client, ta, "/v1/questions", _make_question("Q1", "EX1"))
    assert r.status_code == 200, r.text

    r = _get(client, tb, "/v1/questions/Q1")
    assert r.status_code == 404

    r = _get(client, ta, "/v1/questions/Q1")
    assert r.status_code == 200


def test_rubric_version_bump_required():
    store, tenant, app, client = _setup_app()

    r = _post_json(client, tenant, "/v1/questions", _make_question("Q1", "EX1", rubric_version="v1"))
    assert r.status_code == 200

    changed_items = [
        {"id": "R1", "text_ar": "x", "text_en": "y", "points": 5.0, "polarity": "add"},
    ]
    r = _post_json(client, tenant, "/v1/questions", _make_question(
        "Q1", "EX1", rubric_version="v1", items=changed_items
    ))
    assert r.status_code == 409, r.text

    r = _post_json(client, tenant, "/v1/questions", _make_question(
        "Q1", "EX1", rubric_version="v2", items=changed_items
    ))
    assert r.status_code == 200, r.text


def test_calibration_replace():
    store, tenant, app, client = _setup_app()

    r = _post_json(client, tenant, "/v1/questions", _make_question("Q1", "EX1"))
    assert r.status_code == 200

    r = _post_json(client, tenant, "/v1/questions/Q1/calibration", {
        "calibration": [{"answer": f"c{i}", "item_ids": []} for i in range(24)],
    })
    assert r.status_code in (400, 422)

    r = _post_json(client, tenant, "/v1/questions/Q1/calibration", {
        "calibration": [{"answer": f"new {i}", "item_ids": []} for i in range(25)],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["calibration"]) == 25
    assert body["calibration"][0]["answer"] == "new 0"


def test_submission_for_unregistered_question_rejected():
    store = InMemorySubmissionStore()
    tenant = store.create_tenant("t-a", "A", "key-a", "secret-a-" + "x" * 56)
    app = create_app(store, tenant_auth=True, require_registered_questions=True)
    client = TestClient(app)

    r = _post_json(client, tenant, "/v1/submissions", {
        "submissions": [{
            "submission_id": "s-1",
            "student_id": "st-1",
            "question_id": "UNKNOWN-Q",
            "answer": "x",
        }]
    })
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["accepted"] == []
    assert len(body["rejected"]) == 1
    assert body["rejected"][0]["reason"] == "unknown_question"

    # Now register Q1 and confirm submission for it is accepted under the same flag.
    r = _post_json(client, tenant, "/v1/questions", _make_question("Q1", "EX1"))
    assert r.status_code == 200, r.text
    r = _post_json(client, tenant, "/v1/submissions", {
        "submissions": [{
            "submission_id": "s-2",
            "student_id": "st-1",
            "question_id": "Q1",
            "answer": "F = ma",
        }]
    })
    assert r.json()["accepted"] == ["s-2"]


def test_worker_loads_questions_from_store():
    from gapi.worker import run_once
    store = InMemorySubmissionStore()
    store.create_tenant("t-a", "A", "key-a", "secret-a-" + "x" * 56)
    q = Question.model_validate(_make_question("Q1", "EX1"))
    store.save_question("t-a", q)
    store.enqueue(Submission(
        submission_id="t-a/s-1", student_id="st-1",
        question_id="Q1", answer="F = ma",
    ))

    qs = load_questions_from_store(store)
    assert "Q1" in qs

    stats = run_once(
        store, qs, lambda _q: MockClient(mode="dash"),
        model="mock", provider="mock", batch_size=20,
    )
    assert stats.graded >= 1
    assert store.get_grade("t-a/s-1") is not None


def test_known_question_ids_static_still_works():
    store = InMemorySubmissionStore()
    ta = store.create_tenant("t-a", "A", "key-a", "secret-a-" + "x" * 56)
    app = create_app(store, tenant_auth=True, known_question_ids={"Q1"})
    client = TestClient(app)

    r = _post_json(client, ta, "/v1/submissions", {
        "submissions": [{"submission_id": "s-1", "student_id": "st-1", "question_id": "Q1", "answer": "x"}]
    })
    assert "s-1" in r.json()["accepted"]

    r = _post_json(client, ta, "/v1/submissions", {
        "submissions": [{"submission_id": "s-2", "student_id": "st-1", "question_id": "Q2", "answer": "y"}]
    })
    assert r.json()["accepted"] == []
    assert r.json()["rejected"][0]["reason"] == "unknown_question"
