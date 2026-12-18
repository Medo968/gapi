"""Phase 2 task 22 - request body size limit.

Rejects requests whose Content-Length exceeds a configurable limit with 413.
POST/PUT/PATCH without Content-Length get 411 (Content-Length required) to
prevent bypass via chunked encoding. GET and other bodyless methods pass
through. Setting default: 10 MB (GAPI_MAX_REQUEST_BYTES).

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.config import ConfigError, Settings
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore

pytestmark = pytest.mark.synthetic


def _payload(sid, answer="short"):
    return {
        "submission_id": sid,
        "student_id": "STU",
        "question_id": "Q1",
        "answer": answer,
    }


# ---- settings ----

def test_settings_default_max_request_bytes():
    s = Settings.from_env({})
    assert s.max_request_bytes == 10_000_000


def test_settings_max_request_bytes_from_env():
    s = Settings.from_env({"GAPI_MAX_REQUEST_BYTES": "5000"})
    assert s.max_request_bytes == 5000


def test_settings_rejects_zero_max_request_bytes():
    with pytest.raises(ConfigError, match="max_request_bytes"):
        Settings.from_env({"GAPI_MAX_REQUEST_BYTES": "0"})


def test_settings_rejects_negative_max_request_bytes():
    with pytest.raises(ConfigError, match="max_request_bytes"):
        Settings.from_env({"GAPI_MAX_REQUEST_BYTES": "-1"})


# ---- create_app behaviour ----

def test_app_without_limit_accepts_any_size():
    store = InMemorySubmissionStore()
    app = create_app(store)
    client = TestClient(app)
    big_answer = "x" * 100_000
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1", big_answer)]})
    assert r.status_code == 202


def test_app_with_limit_accepts_small_request():
    store = InMemorySubmissionStore()
    app = create_app(store, max_request_bytes=10_000)
    client = TestClient(app)
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    assert r.status_code == 202
    assert store.get_status("S1") == "pending"


def test_app_with_limit_rejects_oversized_request():
    store = InMemorySubmissionStore()
    app = create_app(store, max_request_bytes=100)
    client = TestClient(app)
    big_answer = "x" * 500
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1", big_answer)]})
    assert r.status_code == 413


def test_oversized_request_does_not_reach_store():
    store = InMemorySubmissionStore()
    app = create_app(store, max_request_bytes=100)
    client = TestClient(app)
    big_answer = "x" * 500
    client.post("/v1/submissions", json={"submissions": [_payload("S1", big_answer)]})
    assert store.get_status("S1") is None


# ---- boundary ----

def test_body_exactly_at_limit_allowed():
    store = InMemorySubmissionStore()
    body = b'{"submissions":[{"submission_id":"S1","student_id":"STU","question_id":"Q1","answer":"a"}]}'
    app = create_app(store, max_request_bytes=len(body))
    client = TestClient(app)
    r = client.post("/v1/submissions", content=body,
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 202


def test_body_one_byte_over_limit_rejected():
    store = InMemorySubmissionStore()
    body = b'{"submissions":[{"submission_id":"S1","student_id":"STU","question_id":"Q1","answer":"a"}]}'
    app = create_app(store, max_request_bytes=len(body) - 1)
    client = TestClient(app)
    r = client.post("/v1/submissions", content=body,
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 413


# ---- Content-Length requirement ----

def test_post_without_content_length_rejected_411():
    """Chunked encoding bypass attempt: POST with no Content-Length header."""
    store = InMemorySubmissionStore()
    app = create_app(store, max_request_bytes=1000)
    client = TestClient(app)
    def body_iter():
        yield b'{"submissions":[{"submission_id":"S1","student_id":"STU","question_id":"Q1","answer":"a"}]}'
    r = client.post("/v1/submissions", content=body_iter(),
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 411


# ---- other methods not blocked ----

def test_get_not_blocked_by_size_limit():
    store = InMemorySubmissionStore()
    store.enqueue(Submission(submission_id="S1", student_id="STU",
                              question_id="Q1", answer="a"))
    app = create_app(store, max_request_bytes=50)
    client = TestClient(app)
    assert client.get("/v1/submissions/S1").status_code == 200


def test_healthz_not_blocked_by_size_limit():
    store = InMemorySubmissionStore()
    app = create_app(store, max_request_bytes=50)
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200


# ---- api_main wires setting into create_app ----

def test_api_main_wires_max_request_bytes(monkeypatch, tmp_path):
    from gapi.api import __main__ as api_main
    from gapi.config import Settings

    captured = {}
    original = api_main.create_app
    def spy(store, **kw):
        captured.update(kw)
        return original(store, **kw)
    monkeypatch.setattr(api_main, "create_app", spy)

    settings = Settings.from_env({
        "GAPI_STORE_PATH": str(tmp_path / "g.db"),
        "GAPI_MAX_REQUEST_BYTES": "100000",
    })
    app = api_main.build_app(settings)
    try:
        assert captured.get("max_request_bytes") == 100000
    finally:
        app.state.store.close()
