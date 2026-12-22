"""J7 - webhook delivery concurrency: ThreadPoolExecutor, only HTTP in pool
threads, store on calling thread, one in-flight per tenant. SYNTHETIC."""
from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from gapi import webhooks
from gapi.store import InMemorySubmissionStore

pytestmark = pytest.mark.synthetic

NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
URL = "https://hooks.example.com/gapi"


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _store_with_tenant():
    s = InMemorySubmissionStore()
    s.create_tenant("ta", "A", "key_a", "a" * 64)
    s.set_tenant_webhook("ta", URL)
    return s


def _multi_store(n):
    s = InMemorySubmissionStore()
    for i in range(n):
        tid = f"t{i}"
        s.create_tenant(tid, tid.upper(), f"key_{i}", "s" * 64)
        s.set_tenant_webhook(tid, URL)
        s.enqueue_webhook_event(tid, "{}", NOW.isoformat())
    return s


def test_j7_concurrent_faster_than_serial(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)

    def handler(req):
        time.sleep(0.1)
        return httpx.Response(200)

    s1 = _multi_store(8)
    with _client(handler) as c:
        t0 = time.perf_counter()
        webhooks.run_once(s1, client=c, now=NOW, concurrency=1)
        serial = time.perf_counter() - t0
    s2 = _multi_store(8)
    with _client(handler) as c:
        t0 = time.perf_counter()
        webhooks.run_once(s2, client=c, now=NOW, concurrency=4)
        conc = time.perf_counter() - t0
    assert conc < serial * 0.5, f"serial={serial:.3f}s concurrent={conc:.3f}s"
    assert all(e["delivered_at"] is not None for e in s2._outbox)


def test_j7_failure_does_not_block_others(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    s = _multi_store(8)

    def handler(req):
        if req.headers.get("x-gapi-key") == "key_0":
            return httpx.Response(500)
        return httpx.Response(200)

    with _client(handler) as c:
        webhooks.run_once(s, client=c, now=NOW, concurrency=4)
    delivered = [e for e in s._outbox if e["delivered_at"] is not None]
    failed = [e for e in s._outbox if e["delivered_at"] is None]
    assert len(delivered) == 7
    assert len(failed) == 1
    assert failed[0]["attempts"] == 1 and not failed[0]["dead"]


class _ThreadSpyStore:
    def __init__(self, inner):
        self._inner = inner
        self.idents = []
        self._lock = threading.Lock()

    def _rec(self):
        with self._lock:
            self.idents.append(threading.get_ident())

    def webhook_due(self, *a, **k):
        self._rec(); return self._inner.webhook_due(*a, **k)

    def get_tenant(self, *a, **k):
        self._rec(); return self._inner.get_tenant(*a, **k)

    def get_tenant_webhook(self, *a, **k):
        self._rec(); return self._inner.get_tenant_webhook(*a, **k)

    def webhook_mark_delivered(self, *a, **k):
        self._rec(); return self._inner.webhook_mark_delivered(*a, **k)

    def webhook_mark_failed(self, *a, **k):
        self._rec(); return self._inner.webhook_mark_failed(*a, **k)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_j7_store_only_on_calling_thread(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    spy = _ThreadSpyStore(_multi_store(8))
    main_ident = threading.get_ident()
    with _client(lambda req: httpx.Response(200)) as c:
        webhooks.run_once(spy, client=c, now=NOW, concurrency=4)
    assert spy.idents, "store must have been touched"
    assert all(i == main_ident for i in spy.idents), "store touched off the calling thread"


def test_j7_one_in_flight_per_tenant(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    s = _store_with_tenant()
    s.enqueue_webhook_event("ta", "{}", NOW.isoformat())
    second = dict(s._outbox[0]); second["id"] = 9999
    s._outbox.append(second)
    active, peak = {}, {}
    lock = threading.Lock()

    def handler(req):
        key = req.headers.get("x-gapi-key")
        with lock:
            active[key] = active.get(key, 0) + 1
            peak[key] = max(peak.get(key, 0), active[key])
        time.sleep(0.05)
        with lock:
            active[key] -= 1
        return httpx.Response(200)

    with _client(handler) as c:
        webhooks.run_once(s, client=c, now=NOW, concurrency=4)
    assert peak.get("key_a", 0) == 1, "more than one in-flight event for a tenant"
    assert all(e["delivered_at"] is not None for e in s._outbox)


def test_j7_retry_reschedule_unchanged_concurrent(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    s = _store_with_tenant()
    s.enqueue_webhook_event("ta", "{}", NOW.isoformat())
    with _client(lambda req: httpx.Response(500)) as c:
        webhooks.run_once(s, client=c, now=NOW, concurrency=4)
    e = s._outbox[0]
    assert e["attempts"] == 1 and not e["dead"]
    assert e["next_attempt_at"] == (NOW + timedelta(seconds=60)).isoformat()


def test_j7_config_webhook_concurrency_default():
    from gapi.config import Settings, ConfigError
    assert Settings.from_env({}).webhook_concurrency == 4
    assert Settings.from_env({"GAPI_WEBHOOK_CONCURRENCY": "8"}).webhook_concurrency == 8
    with pytest.raises(ConfigError):
        Settings.from_env({"GAPI_WEBHOOK_CONCURRENCY": "0"})
    with pytest.raises(ConfigError):
        Settings.from_env({"GAPI_WEBHOOK_CONCURRENCY": "33"})