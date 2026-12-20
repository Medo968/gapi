"""H10 webhooks: netguard, signed delivery, retry/dead, coalescing, worker emission.

SYNTHETIC plumbing evidence only. MockTransport + stub resolver; no real network.
"""

from __future__ import annotations

import json
import socket
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from gapi import admin as admin_mod
from gapi import netguard, webhooks
from gapi.netguard import WebhookURLError, check_webhook_url
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore
from gapi.tenant_auth import verify
from gapi.worker import run_once as worker_run_once
from gapi.llm import MockClient

pytestmark = pytest.mark.synthetic

NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
URL = "https://hooks.example.com/gapi"


def _resolver(ip):
    def resolve(host, port, type=None):
        fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(fam, socket.SOCK_STREAM, 6, "", (ip, port))]
    return resolve


def _sub(sid, qid="Q1", answer="a"):
    return Submission(submission_id=sid, student_id="STU", question_id=qid, answer=answer)


def _store_with_tenant(webhook=URL):
    s = InMemorySubmissionStore()
    s.create_tenant("ta", "A", "key_a", "a" * 64)
    if webhook is not None:
        s.set_tenant_webhook("ta", webhook)
    return s


# ---- netguard ----

@pytest.mark.parametrize("url,ip", [
    ("http://hooks.example.com/x", "93.184.216.34"),
    ("https://hooks.example.com/x", "127.0.0.1"),
    ("https://hooks.example.com/x", "10.0.0.5"),
    ("https://hooks.example.com/x", "169.254.169.254"),
    ("https://hooks.example.com/x", "::1"),
    ("https://hooks.example.com/x", "fc00::1"),
    ("https://hooks.example.com/x", "224.0.0.1"),
])
def test_h10_netguard_rejects(url, ip):
    with pytest.raises(WebhookURLError):
        check_webhook_url(url, resolver=_resolver(ip))


def test_h10_netguard_rejects_userinfo_and_unresolved():
    with pytest.raises(WebhookURLError):
        check_webhook_url("https://user:pass@hooks.example.com/x", resolver=_resolver("93.184.216.34"))
    def bad(host, port, type=None):
        raise socket.gaierror("nope")
    with pytest.raises(WebhookURLError):
        check_webhook_url("https://nope.example.com/x", resolver=bad)


def test_h10_netguard_accepts_public():
    assert check_webhook_url(URL, resolver=_resolver("93.184.216.34")) is True


def test_h10_admin_set_webhook_validates(monkeypatch, tmp_path):
    monkeypatch.setattr(admin_mod, "check_webhook_url",
                        lambda url: check_webhook_url(url, resolver=_resolver("93.184.216.34")))
    env = {"GAPI_STORE_PATH": str(tmp_path / "a.db")}
    assert admin_mod.main(["tenant-create", "--id", "ta", "--name", "A"], env=env) == 0
    assert admin_mod.main(["tenant-set-webhook", "--id", "ta", "--url", "http://x.example.com"], env=env) == 2
    assert admin_mod.main(["tenant-set-webhook", "--id", "ta", "--url", URL], env=env) == 0


# ---- delivery ----

def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_h10_delivery_2xx_marks_delivered(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    s = _store_with_tenant()
    eid = s.enqueue_webhook_event("ta", json.dumps({"event": "grades.available"}), NOW.isoformat())
    with _client(lambda req: httpx.Response(200)) as c:
        webhooks.run_once(s, client=c, now=NOW)
    assert s._outbox[0]["delivered_at"] is not None and not s._outbox[0]["dead"]


def test_h10_delivery_signature_verifies(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    s = _store_with_tenant()
    s.enqueue_webhook_event("ta", json.dumps({"event": "grades.available"}), NOW.isoformat())
    captured = {}
    def handler(req):
        captured["headers"] = dict(req.headers)
        captured["body"] = req.content
        captured["path"] = req.url.path
        captured["query"] = req.url.query.decode()
        return httpx.Response(200)
    with _client(handler) as c:
        webhooks.run_once(s, client=c, now=NOW)
    tenant = verify(s, captured["headers"], "POST", captured["path"], captured["query"],
                    captured["body"], now=int(NOW.timestamp()))
    assert tenant is not None and tenant.tenant_id == "ta"


def test_h10_delivery_500_reschedules_60s(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    s = _store_with_tenant()
    s.enqueue_webhook_event("ta", "{}", NOW.isoformat())
    with _client(lambda req: httpx.Response(500)) as c:
        webhooks.run_once(s, client=c, now=NOW)
    e = s._outbox[0]
    assert e["attempts"] == 1 and not e["dead"] and e["delivered_at"] is None
    assert e["next_attempt_at"] == (NOW + timedelta(seconds=60)).isoformat()
    assert e["last_error"] == "HTTP 500"


def test_h10_delivery_dead_after_8(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    s = _store_with_tenant()
    s.enqueue_webhook_event("ta", "{}", NOW.isoformat())
    now = NOW
    with _client(lambda req: httpx.Response(500)) as c:
        for _ in range(8):
            webhooks.deliver_event(s, dict(s._outbox[0]), client=c, now=now)
            now = now + timedelta(days=1)
    assert s._outbox[0]["dead"] and s._outbox[0]["attempts"] == 8
    assert s._outbox[0]["last_error"]


def test_h10_coalescing():
    s = _store_with_tenant()
    id1 = s.enqueue_webhook_event("ta", "{}", NOW.isoformat())
    id2 = s.enqueue_webhook_event("ta", "{}", NOW.isoformat())
    assert id1 is not None and id2 is None and len(s._outbox) == 1


def test_h10_302_not_followed(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url", lambda url: True)
    s = _store_with_tenant()
    s.enqueue_webhook_event("ta", "{}", NOW.isoformat())
    calls = []
    def handler(req):
        calls.append(str(req.url))
        return httpx.Response(302, headers={"Location": "https://elsewhere.example.com/"})
    with _client(handler) as c:
        webhooks.run_once(s, client=c, now=NOW)
    assert len(calls) == 1
    assert s._outbox[0]["delivered_at"] is None and s._outbox[0]["attempts"] == 1


def test_h10_delivery_rejects_private_url(monkeypatch):
    monkeypatch.setattr(webhooks, "check_webhook_url",
                        lambda url: check_webhook_url(url, resolver=_resolver("10.0.0.5")))
    s = _store_with_tenant(webhook="https://private.example.com/x")
    s.enqueue_webhook_event("ta", "{}", NOW.isoformat())
    with _client(lambda req: httpx.Response(200)) as c:
        webhooks.run_once(s, client=c, now=NOW)
    assert s._outbox[0]["dead"] and s._outbox[0]["delivered_at"] is None


# ---- worker emission ----

def test_h10_worker_emits_only_for_webhook_tenants_not_paused(make_question):
    q = make_question("text", question_id="Q1")
    s = InMemorySubmissionStore()
    s.create_tenant("ta", "A", "ka", "a" * 64)
    s.create_tenant("tb", "B", "kb", "b" * 64)
    s.create_tenant("tc", "C", "kc", "c" * 64)
    s.set_tenant_webhook("ta", URL)
    s.set_tenant_webhook("tc", URL)
    s.set_tenant_paused("tc", True)
    for tid in ("ta", "tb", "tc"):
        s.enqueue_checked(_sub(f"{tid}/1"), tenant_id=tid, content_hash="h")
    worker_run_once(s, {"Q1": q}, lambda _q: MockClient(mode="full"),
                    model="mock", provider="mock")
    tids = {e["tenant_id"] for e in s._outbox}
    assert tids == {"ta"}
    payload = json.loads(s._outbox[0]["payload"])
    assert payload["event"] == "grades.available" and payload["tenant_id"] == "ta"