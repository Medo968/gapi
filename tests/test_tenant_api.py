"""H4 chunk 3b - tenant-scoped API: HMAC dependency, namespacing, conflicts,
metrics token, legacy compatibility. SYNTHETIC (rule 9).
"""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.observability import Metrics
from gapi.schema import Grade
from gapi.store import InMemorySubmissionStore
from gapi.tenant_auth import sign

pytestmark = pytest.mark.synthetic


@pytest.fixture
def store():
    s = InMemorySubmissionStore()
    s.create_tenant("acme", "Acme", "gk_acme", "a" * 64)
    s.create_tenant("beta", "Beta", "gk_beta", "b" * 64)
    return s


@pytest.fixture
def client(store):
    return TestClient(create_app(store, tenant_auth=True))


def _post(client, secret, key_id, payload, ts=None):
    body = json.dumps(payload).encode("utf-8")
    ts = int(time.time()) if ts is None else ts
    sig = sign(secret, ts, "POST", "/v1/submissions", "", body)
    headers = {"X-Gapi-Key": key_id, "X-Gapi-Timestamp": str(ts),
               "X-Gapi-Signature": sig, "Content-Type": "application/json"}
    return client.post("/v1/submissions", content=body, headers=headers)


def _get(client, secret, key_id, path):
    ts = int(time.time())
    sig = sign(secret, ts, "GET", path, "", b"")
    headers = {"X-Gapi-Key": key_id, "X-Gapi-Timestamp": str(ts), "X-Gapi-Signature": sig}
    return client.get(path, headers=headers)


def _grade(sid):
    return Grade(submission_id=sid, item_ids=["R1"], score=1.0, max_score=1.5, reason="r",
                 tier=2, status="auto", flags=[], model="m", provider="p",
                 prompt_version="p1", rubric_version="v1")


def _payload(answer="a", student="A"):
    return {"submissions": [{"submission_id": "1001", "student_id": student,
                             "question_id": "Q1", "answer": answer}]}


def test_two_tenants_same_client_id_both_stored(client, store):
    r1 = _post(client, "a" * 64, "gk_acme", _payload(student="A"))
    assert r1.status_code == 202 and r1.json()["accepted"] == ["1001"]
    r2 = _post(client, "b" * 64, "gk_beta", _payload(answer="b", student="B"))
    assert r2.status_code == 202 and r2.json()["accepted"] == ["1001"]
    assert store.get_status("acme/1001") == "pending"
    assert store.get_status("beta/1001") == "pending"


def test_handler_receives_body(client, store):
    _post(client, "a" * 64, "gk_acme", _payload(answer="hello"))
    pending = store.pending()
    assert len(pending) == 1 and pending[0].answer == "hello"


def test_tenant_cannot_see_other_grade(client, store):
    _post(client, "a" * 64, "gk_acme", _payload())
    store.save_grade(_grade("acme/1001"))
    ga = _get(client, "a" * 64, "gk_acme", "/v1/grades/1001")
    assert ga.status_code == 200 and ga.json()["submission_id"] == "1001"
    gb = _get(client, "b" * 64, "gk_beta", "/v1/grades/1001")
    assert gb.status_code == 404


def test_get_submission_scoped(client, store):
    _post(client, "a" * 64, "gk_acme", _payload())
    sa = _get(client, "a" * 64, "gk_acme", "/v1/submissions/1001")
    assert sa.status_code == 200 and sa.json() == {"submission_id": "1001", "status": "pending"}
    sb = _get(client, "b" * 64, "gk_beta", "/v1/submissions/1001")
    assert sb.status_code == 404


def test_duplicate_then_conflict_original_untouched(client, store):
    assert _post(client, "a" * 64, "gk_acme", _payload()).json()["accepted"] == ["1001"]
    assert _post(client, "a" * 64, "gk_acme", _payload()).json()["duplicates"] == ["1001"]
    rc = _post(client, "a" * 64, "gk_acme", _payload(answer="different"))
    assert rc.json()["conflicts"] == ["1001"]
    assert store.get_status("acme/1001") == "pending"
    assert store.pending()[0].answer == "a"


@pytest.mark.parametrize("case", ["wrong_secret", "altered_body", "old_ts", "future_ts", "unknown_key", "missing_headers"])
def test_auth_failures_identical_401(client, case):
    body = json.dumps(_payload()).encode()
    now = int(time.time())
    ts, secret, key = now, "a" * 64, "gk_acme"
    if case == "wrong_secret":
        secret = "c" * 64
    if case == "old_ts":
        ts = now - 360
    if case == "future_ts":
        ts = now + 360
    if case == "unknown_key":
        key = "gk_nope"
    sig = sign(secret, ts, "POST", "/v1/submissions", "", body)
    headers = {"X-Gapi-Key": key, "X-Gapi-Timestamp": str(ts),
               "X-Gapi-Signature": sig, "Content-Type": "application/json"}
    if case == "altered_body":
        body = json.dumps(_payload(answer="TAMPER")).encode()
    if case == "missing_headers":
        headers = {"Content-Type": "application/json"}
    r = client.post("/v1/submissions", content=body, headers=headers)
    assert r.status_code == 401
    assert r.json() == {"detail": "unauthorized"}


def test_legacy_mode_no_signature_needed():
    s = InMemorySubmissionStore()
    c = TestClient(create_app(s))
    r = c.post("/v1/submissions", json=_payload())
    assert r.status_code == 202 and r.json()["accepted"] == ["1001"] and r.json()["conflicts"] == []
    assert s.get_status("1001") == "pending"


def test_legacy_bearer_still_works():
    s = InMemorySubmissionStore()
    c = TestClient(create_app(s, api_token="tok"))
    assert c.post("/v1/submissions", json=_payload()).status_code == 401
    assert c.post("/v1/submissions", json=_payload(), headers={"Authorization": "Bearer tok"}).status_code == 202


def test_metrics_token_required():
    s = InMemorySubmissionStore()
    c = TestClient(create_app(s, metrics=Metrics(), metrics_token="mt"))
    assert c.get("/metrics").status_code == 401
    assert c.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/metrics", headers={"Authorization": "Bearer mt"}).status_code == 200


def test_metrics_open_when_no_token():
    s = InMemorySubmissionStore()
    c = TestClient(create_app(s, metrics=Metrics()))
    assert c.get("/metrics").status_code == 200