"""Phase 2 task 10 - bearer token auth.

Optional API auth for the ingest layer. When api_token is None (default), no
auth check happens (dev / offline / tests). When api_token is set, every
non-health endpoint requires Authorization: Bearer <token>.

Health endpoints (/healthz, /readyz) are always open so the load balancer
probe keeps working.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.auth import check_bearer
from gapi.store import InMemorySubmissionStore

pytestmark = pytest.mark.synthetic


def _payload(sid, qid="Q1", answer="a", student="STU"):
    return {
        "submission_id": sid,
        "student_id": student,
        "question_id": qid,
        "answer": answer,
    }


# ---- check_bearer ----

def test_check_bearer_no_token_configured_allows_anything():
    assert check_bearer(None, None) is True
    assert check_bearer("Bearer anything", None) is True
    assert check_bearer("garbage", None) is True


def test_check_bearer_requires_header():
    assert check_bearer(None, "secret") is False
    assert check_bearer("", "secret") is False


def test_check_bearer_accepts_correct_token():
    assert check_bearer("Bearer secret", "secret") is True


def test_check_bearer_rejects_wrong_token():
    assert check_bearer("Bearer wrong", "secret") is False
    assert check_bearer("Bearer SECRET", "secret") is False  # case-sensitive


def test_check_bearer_rejects_wrong_scheme():
    assert check_bearer("Basic secret", "secret") is False
    assert check_bearer("Token secret", "secret") is False


def test_check_bearer_scheme_is_case_insensitive():
    assert check_bearer("bearer secret", "secret") is True
    assert check_bearer("BEARER secret", "secret") is True


def test_check_bearer_rejects_malformed_header():
    assert check_bearer("Bearer", "secret") is False
    assert check_bearer("secret", "secret") is False
    assert check_bearer("Bearer secret extra", "secret") is False


# ---- API without token ----

def test_api_without_token_allows_request():
    store = InMemorySubmissionStore()
    client = TestClient(create_app(store))
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    assert r.status_code == 202


# ---- API with token ----

def test_api_with_token_rejects_missing_header():
    store = InMemorySubmissionStore()
    client = TestClient(create_app(store, api_token="secret"))
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    assert r.status_code == 401
    assert store.get_status("S1") is None, "rejected request must not reach the store"


def test_api_with_token_rejects_wrong_token():
    store = InMemorySubmissionStore()
    client = TestClient(create_app(store, api_token="secret"))
    r = client.post(
        "/v1/submissions",
        json={"submissions": [_payload("S1")]},
        headers={"Authorization": "Bearer wrong"},
    )
    assert r.status_code == 401


def test_api_with_token_accepts_correct_token():
    store = InMemorySubmissionStore()
    client = TestClient(create_app(store, api_token="secret"))
    r = client.post(
        "/v1/submissions",
        json={"submissions": [_payload("S1")]},
        headers={"Authorization": "Bearer secret"},
    )
    assert r.status_code == 202
    assert store.get_status("S1") == "pending"


def test_api_with_token_rejects_get_submission_without_auth():
    store = InMemorySubmissionStore()
    store.enqueue(__import__("gapi.schema", fromlist=["Submission"]).Submission(
        submission_id="S1", student_id="STU", question_id="Q1", answer="a",
    ))
    client = TestClient(create_app(store, api_token="secret"))
    r = client.get("/v1/submissions/S1")
    assert r.status_code == 401


def test_api_with_token_allows_get_submission_with_auth():
    from gapi.schema import Submission
    store = InMemorySubmissionStore()
    store.enqueue(Submission(
        submission_id="S1", student_id="STU", question_id="Q1", answer="a",
    ))
    client = TestClient(create_app(store, api_token="secret"))
    r = client.get(
        "/v1/submissions/S1",
        headers={"Authorization": "Bearer secret"},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "pending"


def test_health_endpoints_are_always_open():
    store = InMemorySubmissionStore()
    client = TestClient(create_app(store, api_token="secret"))
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
