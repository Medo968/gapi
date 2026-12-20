"""J3 - tenant verify() runs off the event loop; the global pause blocks
writes only, reads (including POST /v1/grades/lookup) stay up. SYNTHETIC."""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.store import InMemorySubmissionStore
from gapi.tenant_auth import sign

pytestmark = pytest.mark.synthetic

_NOW = 1_800_000_000
_SECRET = "s" * 64


class _SpyStore(InMemorySubmissionStore):
    def __init__(self):
        super().__init__()
        self.loop_flags = []

    def get_tenant_by_key(self, key_id):
        try:
            asyncio.get_running_loop()
            on_loop = True
        except RuntimeError:
            on_loop = False
        self.loop_flags.append(on_loop)
        return super().get_tenant_by_key(key_id)


def _headers(method, path, body=b"", query=""):
    ts = str(_NOW)
    return {
        "X-GAPI-Key": "gk_j3",
        "X-GAPI-Timestamp": ts,
        "X-GAPI-Signature": sign(_SECRET, ts, method, path, query, body),
    }


def _store_with_tenant():
    s = _SpyStore()
    s.create_tenant("t1", "T1", "gk_j3", _SECRET)
    return s


def test_verify_runs_in_threadpool_for_get_and_post():
    store = _store_with_tenant()
    app = create_app(store, tenant_auth=True, clock=lambda: _NOW)
    client = TestClient(app)
    r = client.get("/v1/grades", headers=_headers("GET", "/v1/grades"))
    assert r.status_code == 200
    body = json.dumps({"submission_ids": ["nope"]}).encode()
    r = client.post("/v1/grades/lookup", content=body,
                    headers={**_headers("POST", "/v1/grades/lookup", body),
                             "Content-Type": "application/json"})
    assert r.status_code == 200
    assert len(store.loop_flags) == 2
    assert not any(store.loop_flags), f"verify ran on the event loop: {store.loop_flags}"


def test_pause_blocks_writes_not_reads(tmp_path):
    store = _store_with_tenant()
    pause = tmp_path / "pause"
    pause.write_text("paused")
    app = create_app(store, tenant_auth=True, pause_file=str(pause), clock=lambda: _NOW)
    client = TestClient(app)
    sub = {"submissions": [{"submission_id": "S1", "student_id": "STU",
                            "question_id": "Q1", "answer": "synthetic"}]}
    body = json.dumps(sub).encode()
    r = client.post("/v1/submissions", content=body,
                    headers={**_headers("POST", "/v1/submissions", body),
                             "Content-Type": "application/json"})
    assert r.status_code == 503
    r = client.get("/v1/grades", headers=_headers("GET", "/v1/grades"))
    assert r.status_code == 200
    body2 = json.dumps({"submission_ids": ["S1"]}).encode()
    r = client.post("/v1/grades/lookup", content=body2,
                    headers={**_headers("POST", "/v1/grades/lookup", body2),
                             "Content-Type": "application/json"})
    assert r.status_code == 200