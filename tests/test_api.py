"""Phase 2 task 2 - FastAPI ingest layer.

Thin HTTP surface over SubmissionStore: no model calls, no Pipeline import,
no business logic. Enqueue is idempotent (duplicate submission_id -> body
reports duplicate, no re-insert).

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.schema import Grade
from gapi.store import InMemorySubmissionStore

pytestmark = pytest.mark.synthetic


def _payload(sid, qid="Q1", answer="a", student="STU"):
    return {
        "submission_id": sid,
        "student_id": student,
        "question_id": qid,
        "answer": answer,
    }


def _grade(sid, status="auto", item_ids=("R1",), flags=()):
    return Grade(
        submission_id=sid, item_ids=list(item_ids), score=1.0, max_score=1.5,
        reason="r", tier=2, status=status, flags=list(flags),
        model="m", provider="p", prompt_version="p1", rubric_version="v1",
    )


@pytest.fixture
def store():
    return InMemorySubmissionStore()


@pytest.fixture
def client(store):
    return TestClient(create_app(store))


# ---- health ----

def test_healthz_returns_200(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_readyz_returns_200_when_store_healthy(client):
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"


# ---- POST /v1/submissions ----

def test_post_single_returns_202_and_enqueues(client, store):
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    assert r.status_code == 202
    body = r.json()
    assert body["accepted"] == ["S1"]
    assert body["duplicates"] == []
    assert store.get_status("S1") == "pending"


def test_post_batch_enqueues_all(client, store):
    batch = [_payload(f"S{i}") for i in range(1, 4)]
    r = client.post("/v1/submissions", json={"submissions": batch})
    assert r.status_code == 202
    assert set(r.json()["accepted"]) == {"S1", "S2", "S3"}
    assert len(store.pending()) == 3


def test_post_duplicate_is_marked_duplicate(client, store):
    client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    assert r.status_code == 202
    assert r.json()["accepted"] == []
    assert r.json()["duplicates"] == ["S1"]
    assert len(store.pending()) == 1


def test_post_mixed_new_and_duplicate(client):
    client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    r = client.post("/v1/submissions", json={
        "submissions": [_payload("S1"), _payload("S2")]
    })
    assert r.json()["accepted"] == ["S2"]
    assert r.json()["duplicates"] == ["S1"]


def test_post_empty_batch_is_422(client):
    r = client.post("/v1/submissions", json={"submissions": []})
    assert r.status_code == 422


def test_post_missing_field_is_422(client):
    r = client.post("/v1/submissions", json={
        "submissions": [{"submission_id": "S1"}]
    })
    assert r.status_code == 422


def test_post_extra_field_on_submission_is_422(client):
    r = client.post("/v1/submissions", json={
        "submissions": [{**_payload("S1"), "score": 99}]
    })
    assert r.status_code == 422


# ---- GET ----

def test_get_submission_pending_returns_200(client):
    client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    r = client.get("/v1/submissions/S1")
    assert r.status_code == 200
    assert r.json() == {"submission_id": "S1", "status": "pending"}


def test_get_submission_unknown_is_404(client):
    r = client.get("/v1/submissions/NOPE")
    assert r.status_code == 404


def test_get_grade_unknown_is_404(client):
    r = client.get("/v1/grades/S1")
    assert r.status_code == 404


def test_get_grade_after_save_returns_200(client, store):
    client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    store.save_grade(_grade("S1", status="auto"))
    r = client.get("/v1/grades/S1")
    assert r.status_code == 200
    body = r.json()
    assert body["submission_id"] == "S1"
    assert body["item_ids"] == ["R1"]
    assert body["status"] == "auto"


def test_get_submission_after_grade_shows_updated_status(client, store):
    client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    store.save_grade(_grade("S1", status="review"))
    r = client.get("/v1/submissions/S1")
    assert r.status_code == 200
    assert r.json()["status"] == "review"


# ---- end-to-end ----

def test_enqueue_then_grade_round_trip(client, store):
    r = client.post("/v1/submissions", json={
        "submissions": [_payload("S1", answer="H2O")]
    })
    assert r.status_code == 202
    assert client.get("/v1/submissions/S1").json()["status"] == "pending"

    pending = store.pending()
    assert len(pending) == 1
    assert pending[0].answer == "H2O"
    store.save_grade(_grade("S1", status="auto", item_ids=("R1", "R2")))

    assert client.get("/v1/submissions/S1").json()["status"] == "auto"
    g = client.get("/v1/grades/S1").json()
    assert g["item_ids"] == ["R1", "R2"]
