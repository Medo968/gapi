"""H5b - API pause, rate limit, daily budget. SYNTHETIC."""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.store import InMemorySubmissionStore, open_store
from gapi.tenant_auth import sign

pytestmark = pytest.mark.synthetic


@pytest.fixture
def store():
    s = InMemorySubmissionStore()
    s.create_tenant("acme", "Acme", "gk_acme", "a" * 64)
    return s


def _post(client, payload, secret="a" * 64, key_id="gk_acme", ts=None):
    body = json.dumps(payload).encode()
    ts = int(time.time()) if ts is None else ts
    sig = sign(secret, ts, "POST", "/v1/submissions", "", body)
    h = {"X-Gapi-Key": key_id, "X-Gapi-Timestamp": str(ts),
         "X-Gapi-Signature": sig, "Content-Type": "application/json"}
    return client.post("/v1/submissions", content=body, headers=h)


def _get(client, path, secret="a" * 64, key_id="gk_acme"):
    ts = int(time.time())
    sig = sign(secret, ts, "GET", path, "", b"")
    h = {"X-Gapi-Key": key_id, "X-Gapi-Timestamp": str(ts), "X-Gapi-Signature": sig}
    return client.get(path, headers=h)


def _payload(n=1, answer="a", qid="Q1"):
    return {"submissions": [
        {"submission_id": str(i), "student_id": f"S{i}", "question_id": qid, "answer": answer}
        for i in range(n)
    ]}


def test_paused_tenant_post_403(store):
    store.set_tenant_paused("acme", True)
    c = TestClient(create_app(store, tenant_auth=True))
    r = _post(c, _payload())
    assert r.status_code == 403
    assert r.json() == {"detail": "tenant paused"}


def test_paused_tenant_get_still_works(store):
    store.set_tenant_paused("acme", True)
    c = TestClient(create_app(store, tenant_auth=True))
    r = _get(c, "/v1/submissions/1001")
    assert r.status_code == 404  # not found, but not 403


def test_global_pause_file_returns_503(tmp_path, store):
    pf = tmp_path / "PAUSE"
    pf.write_text("x")
    c = TestClient(create_app(store, tenant_auth=True, pause_file=str(pf)))
    r = _post(c, _payload())
    assert r.status_code == 503
    assert r.headers.get("Retry-After") == "60"


def test_rate_limit_429(store):
    store.set_tenant_limits("acme", rate_per_s=1.0, burst=1)
    c = TestClient(create_app(store, tenant_auth=True))
    r1 = _post(c, _payload(1))
    assert r1.status_code == 202
    r2 = _post(c, _payload(1))
    assert r2.status_code == 429
    assert int(r2.headers["Retry-After"]) >= 1


def test_daily_answer_limit_partial_accept(store):
    store.set_tenant_limits("acme", daily_answer_limit=2)
    c = TestClient(create_app(store, tenant_auth=True))
    r = _post(c, _payload(5))
    assert r.status_code == 202
    body = r.json()
    assert len(body["accepted"]) == 2
    assert len(body["rejected"]) == 3
    assert all(x["reason"] == "daily_limit" for x in body["rejected"])


def test_daily_limit_all_rejected_429(store):
    store.set_tenant_limits("acme", daily_answer_limit=1)
    c = TestClient(create_app(store, tenant_auth=True))
    _post(c, _payload(1))  # uses up the budget
    r = _post(c, _payload(2))
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) > 0


def test_daily_char_limit(store):
    store.set_tenant_limits("acme", daily_char_limit=10)
    c = TestClient(create_app(store, tenant_auth=True))
    r = _post(c, _payload(3, answer="aaaaaaaaaa"))  # 10 chars each
    body = r.json()
    assert len(body["accepted"]) == 1
    assert len(body["rejected"]) == 2
    assert all(x["reason"] == "daily_limit" for x in body["rejected"])


def test_duplicate_does_not_consume_daily_budget(store):
    store.set_tenant_limits("acme", daily_answer_limit=1)
    c = TestClient(create_app(store, tenant_auth=True))
    p = _payload(1)
    r1 = _post(c, p)
    assert r1.json()["accepted"] == ["0"]
    r2 = _post(c, p)  # duplicate
    assert r2.json()["duplicates"] == ["0"]
    p3 = {"submissions": [{"submission_id": "99", "student_id": "S99",
                           "question_id": "Q1", "answer": "other"}]}
    r3 = _post(c, p3)
    assert r3.status_code == 429  # budget already used by accepted item


def test_day_rollover_resets_budget():
    """Using a fake clock the day changes and budget resets."""
    from gapi import api as api_mod
    s = InMemorySubmissionStore()
    s.create_tenant("acme", "Acme", "gk_acme", "a" * 64)
    s.set_tenant_limits("acme", daily_answer_limit=1)
    now = [1700000000.0]  # 2023-11-14 UTC
    c = TestClient(create_app(s, tenant_auth=True, clock=lambda: now[0]))
    r1 = _post(c, _payload(1, answer="a"), ts=int(now[0]))
    assert r1.status_code == 202 and r1.json()["accepted"] == ["0"]
    p_same = {"submissions": [{"submission_id": "1", "student_id": "S1",
                               "question_id": "Q1", "answer": "b"}]}
    r2 = _post(c, p_same, ts=int(now[0]))
    assert r2.status_code == 429
    now[0] += 86400  # next day
    payload2 = {"submissions": [{"submission_id": "2", "student_id": "S2", "question_id": "Q1", "answer": "c"}]}
    r3 = _post(c, payload2, ts=int(now[0]))
    assert r3.status_code == 202 and r3.json()["accepted"] == ["2"]