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


# ---- K5 ----

def _settings(tmp_path, **overrides):
    env = {"GAPI_STORE_PATH": str(tmp_path / "gapi.db"), "GAPI_PROVIDER": "mock"}
    env.update(overrides)
    return Settings.from_env(env)


def test_k5_pause_file_blocks_post_through_build_app(tmp_path):
    pause = tmp_path / "PAUSE"
    pause.write_text("paused", encoding="utf-8")
    settings = _settings(tmp_path, GAPI_PAUSE_FILE=str(pause))
    app = api_main.build_app(settings)
    try:
        client = TestClient(app)
        payload = {"submissions": [{"submission_id": "S1", "student_id": "STU",
                   "question_id": "Q1", "answer": "ans"}]}
        r = client.post("/v1/submissions", json=payload)
        assert r.status_code == 503, (r.status_code, r.text)
    finally:
        app.state.store.close()


def test_k5_reads_still_work_when_paused(tmp_path):
    pause = tmp_path / "PAUSE"
    pause.write_text("paused", encoding="utf-8")
    settings = _settings(tmp_path, GAPI_PAUSE_FILE=str(pause))
    app = api_main.build_app(settings)
    try:
        client = TestClient(app)
        r = client.get("/healthz")
        assert r.status_code == 200, r.text
        r2 = client.get("/v1/submissions/S_missing")
        assert r2.status_code != 503, (r2.status_code, r2.text)
    finally:
        app.state.store.close()


def test_k5_no_pause_file_allows_post(tmp_path):
    settings = _settings(tmp_path, GAPI_PAUSE_FILE=str(tmp_path / "NOPE"))
    app = api_main.build_app(settings)
    try:
        client = TestClient(app)
        payload = {"submissions": [{"submission_id": "S1", "student_id": "STU",
                   "question_id": "Q1", "answer": "ans"}]}
        r = client.post("/v1/submissions", json=payload)
        assert r.status_code in (200, 202), (r.status_code, r.text)
    finally:
        app.state.store.close()
