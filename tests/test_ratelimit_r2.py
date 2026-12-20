import json
import math
import pytest
from fastapi.testclient import TestClient

from gapi.ratelimit import TokenBucket
from gapi.store import InMemorySubmissionStore
from gapi.tenant_auth import sign
from gapi.api import create_app


class _FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += float(dt)


def _batch_payload(count: int, qid: str = "Q1", prefix: str = "sub") -> dict:
    return {
        "submissions": [
            {
                "submission_id": f"{prefix}_{i}",
                "student_id": f"stu_{i}",
                "question_id": qid,
                "answer": f"answer_{i}",
            }
            for i in range(count)
        ]
    }


def _signed_post(client: TestClient, key_id: str, secret: str, ts: str, payload: dict):
    body = json.dumps(payload).encode("utf-8")
    sig = sign(secret, ts, "POST", "/v1/submissions", "", body)
    headers = {
        "Content-Type": "application/json",
        "X-Gapi-Key": key_id,
        "X-Gapi-Timestamp": ts,
        "X-Gapi-Signature": sig,
    }
    return client.post("/v1/submissions", content=body, headers=headers)


@pytest.mark.synthetic
def test_r2_token_bucket_uses_injected_clock_and_refills():
    clock = _FakeClock(100.0)
    bucket = TokenBucket(rate_per_s=5.0, burst=10, clock=clock)

    assert bucket.check(10) == 0
    wait = bucket.check(5)
    assert wait > 0
    assert wait == math.ceil(5.0 / 5.0)

    clock.advance(1.0)
    assert bucket.check(5) == 0


@pytest.mark.synthetic
def test_r2_token_bucket_zero_rate_returns_3600_never_negative():
    clock = _FakeClock(50.0)
    bucket = TokenBucket(rate_per_s=0.0, burst=2, clock=clock)

    assert bucket.check(2) == 0
    wait = bucket.check(1)
    assert wait == 3600
    assert wait > 0


@pytest.mark.synthetic
def test_r2_api_per_answer_charging_413_and_429(tmp_path):
    clock = _FakeClock(1700000000.0)
    store = InMemorySubmissionStore()
    secret = "topsecret_demo_key_123456"
    store.create_tenant("t_demo", name="Demo Tenant", key_id="key_demo_1", secret=secret)
    store.set_tenant_limits("t_demo", rate_per_s=10.0, burst=100)

    wal_root = tmp_path / "wal"
    app = create_app(store, wal_root=wal_root, tenant_auth=True, clock=clock)
    client = TestClient(app)
    ts = str(int(clock()))

    # 101 answers against burst=100 -> 413 and consumes 0 tokens
    r_413 = _signed_post(client, "key_demo_1", secret, ts, _batch_payload(101, prefix="a101"))
    assert r_413.status_code == 413
    assert r_413.json() == {"detail": "batch exceeds tenant burst"}

    # 50 answers against burst=100 -> 202 and consumes 50 tokens (50 left)
    r_50 = _signed_post(client, "key_demo_1", secret, ts, _batch_payload(50, prefix="a50"))
    assert r_50.status_code == 202

    # Next 51 answers immediately -> 429 because only 50 tokens remain
    r_429 = _signed_post(client, "key_demo_1", secret, ts, _batch_payload(51, prefix="a51"))
    assert r_429.status_code == 429
    assert int(r_429.headers.get("Retry-After", "0")) >= 1
