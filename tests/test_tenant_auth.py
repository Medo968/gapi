"""H4 chunk 3a - HMAC request signing/verification + tenant auth settings.
SYNTHETIC (rule 9).
"""
from __future__ import annotations

import hashlib
import hmac
import time

import pytest

from gapi.config import ConfigError, Settings
from gapi.tenants import Tenant
from gapi.tenant_auth import sign, verify

pytestmark = pytest.mark.synthetic


class FakeStore:
    def __init__(self, tenant):
        self._t = tenant

    def get_tenant_by_key(self, key_id):
        return self._t if (self._t and self._t.key_id == key_id) else None


def _tenant(secret="ab" * 32):
    return Tenant(tenant_id="acme", name="Acme", key_id="gk_test", secret=secret)


def _canonical(ts, method, path, query, body):
    bh = hashlib.sha256(body).hexdigest()
    return f"{ts}\n{method}\n{path}\n{query}\n{bh}"


def _headers(secret, ts, method="POST", path="/v1/submissions", query="", body=b'{"x":1}'):
    return {
        "X-Gapi-Key": "gk_test",
        "X-Gapi-Timestamp": str(ts),
        "X-Gapi-Signature": sign(secret, ts, method, path, query, body),
    }


def test_sign_matches_manual_hmac():
    secret = "ab" * 32
    ts = 1_700_000_000
    body = b'{"x":1}'
    expected = hmac.new(secret.encode("utf-8"),
                        _canonical(ts, "POST", "/v1/submissions", "", body).encode("utf-8"),
                        hashlib.sha256).hexdigest()
    assert sign(secret, ts, "POST", "/v1/submissions", "", body) == expected


def test_verify_valid():
    t = _tenant()
    now = int(time.time())
    h = _headers(t.secret, now)
    got = verify(FakeStore(t), h, "POST", "/v1/submissions", "", b'{"x":1}', now=now)
    assert got is not None and got.tenant_id == "acme"


def test_verify_wrong_secret():
    t = _tenant()
    now = int(time.time())
    h = _headers("cd" * 32, now)
    assert verify(FakeStore(t), h, "POST", "/v1/submissions", "", b'{"x":1}', now=now) is None


def test_verify_altered_body():
    t = _tenant()
    now = int(time.time())
    h = _headers(t.secret, now)
    assert verify(FakeStore(t), h, "POST", "/v1/submissions", "", b'{"x":2}', now=now) is None


def test_verify_old_timestamp():
    t = _tenant()
    now = int(time.time())
    ts = now - 360
    h = _headers(t.secret, ts)
    assert verify(FakeStore(t), h, "POST", "/v1/submissions", "", b'{"x":1}', now=now) is None


def test_verify_future_timestamp():
    t = _tenant()
    now = int(time.time())
    ts = now + 360
    h = _headers(t.secret, ts)
    assert verify(FakeStore(t), h, "POST", "/v1/submissions", "", b'{"x":1}', now=now) is None


def test_verify_unknown_key():
    t = _tenant()
    now = int(time.time())
    h = _headers(t.secret, now)
    h["X-Gapi-Key"] = "gk_unknown"
    assert verify(FakeStore(t), h, "POST", "/v1/submissions", "", b'{"x":1}', now=now) is None


def test_verify_missing_headers():
    t = _tenant()
    now = int(time.time())
    assert verify(FakeStore(t), {}, "POST", "/v1/submissions", "", b"", now=now) is None


def test_verify_wrong_method():
    t = _tenant()
    now = int(time.time())
    h = _headers(t.secret, now, method="POST")
    assert verify(FakeStore(t), h, "GET", "/v1/submissions", "", b'{"x":1}', now=now) is None


def test_verify_wrong_path():
    t = _tenant()
    now = int(time.time())
    h = _headers(t.secret, now, path="/v1/submissions")
    assert verify(FakeStore(t), h, "POST", "/v1/grades", "", b'{"x":1}', now=now) is None


def test_verify_query_is_signed():
    t = _tenant()
    now = int(time.time())
    h = _headers(t.secret, now, method="GET", path="/v1/grades", query="limit=10", body=b"")
    assert verify(FakeStore(t), h, "GET", "/v1/grades", "limit=10", b"", now=now) is not None
    assert verify(FakeStore(t), h, "GET", "/v1/grades", "limit=99", b"", now=now) is None


def test_skew_boundary_300_accepted_301_rejected():
    t = _tenant()
    now = int(time.time())
    h = _headers(t.secret, now - 300)
    assert verify(FakeStore(t), h, "POST", "/v1/submissions", "", b'{"x":1}', now=now, skew_s=300) is not None
    h2 = _headers(t.secret, now - 301)
    assert verify(FakeStore(t), h2, "POST", "/v1/submissions", "", b'{"x":1}', now=now, skew_s=300) is None


def test_tenant_auth_default_false():
    assert Settings.from_env({}).tenant_auth is False


def test_auth_skew_default_300():
    assert Settings.from_env({}).auth_skew_s == 300


def test_metrics_token_default_none():
    assert Settings.from_env({}).metrics_token is None


def test_tenant_auth_from_env():
    assert Settings.from_env({"GAPI_TENANT_AUTH": "true"}).tenant_auth is True


def test_auth_skew_from_env():
    assert Settings.from_env({"GAPI_AUTH_SKEW_S": "600"}).auth_skew_s == 600


def test_auth_skew_zero_rejected():
    with pytest.raises(ConfigError, match="auth_skew"):
        Settings.from_env({"GAPI_AUTH_SKEW_S": "0"})


def test_metrics_token_from_env():
    assert Settings.from_env({"GAPI_METRICS_TOKEN": "mt"}).metrics_token == "mt"


def test_tenant_auth_and_require_auth_conflict():
    with pytest.raises(ConfigError, match="mutually exclusive"):
        Settings.from_env({"GAPI_TENANT_AUTH": "true", "GAPI_REQUIRE_AUTH": "true",
                           "GAPI_API_TOKEN": "x"})