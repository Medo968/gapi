"""K4 (rate limit crash) and K5 (pause through build_app). SYNTHETIC."""
from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from gapi.api import __main__ as api_main
from gapi.config import Settings
from gapi.store import InMemorySubmissionStore
from gapi.tenant_auth import sign

pytestmark = pytest.mark.synthetic


class _Clock:
    def __init__(self, now=1700000000.0):
        self.now = now
    def __call__(self):
        return self.now


def _payload(count, prefix="s", qid="Q1"):
    return {"submissions": [
        {"submission_id": f"{prefix}_{i}", "student_id": f"stu_{i}",
         "question_id": qid, "answer": f"answer {i}"}
        for i in range(count)
    ]}


def _signed(client, key_id, secret, ts, payload):
    body = json.dumps(payload).encode("utf-8")
    sig = sign(secret, ts, "POST", "/v1/submissions", "", body)
    return client.post("/v1/submissions", content=body, headers={
        "Content-Type": "application/json",
        "X-Gapi-Key": key_id,
        "X-Gapi-Timestamp": ts,
        "X-Gapi-Signature": sig,
    })


# ---- K4 ----

def test_k4_rate_per_s_without_burst_does_not_crash(tmp_path):
    from gapi.api import create_app

    clock = _Clock()
    store = InMemorySubmissionStore()
    secret = "topsecret_demo_key_123456"
    store.create_tenant("t1", name="T", key_id="k1", secret=secret)
    store.set_tenant_limits("t1", rate_per_s=5.0)  # burst stays None

    app = create_app(store, wal_root=tmp_path / "wal", tenant_auth=True, clock=clock)
    client = TestClient(app, raise_server_exceptions=False)
    ts = str(int(clock()))

    r1 = _signed(client, "k1", secret, ts, _payload(1, prefix="a"))
    assert r1.status_code == 202, r1.text

    r2 = _signed(client, "k1", secret, ts, _payload(5, prefix="b"))
    assert r2.status_code in (429, 413), (r2.status_code, r2.text)


