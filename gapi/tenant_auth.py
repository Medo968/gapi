"""H4 - HMAC-SHA256 request signing for tenant auth.

Canonical string (exact):
    timestamp + "\n" + METHOD + "\n" + url.path + "\n" + url.query + "\n" + sha256_hex(body)

The key is the UTF-8 bytes of the tenant's hex secret string. sign() and
verify() are shared by clients, tests, and the webhook delivery code so there
is exactly one implementation of the scheme.

Replay: the timestamp window covers GETs; POST replays are harmless because
ingest is idempotent (same content -> duplicate, different -> conflict). There
is no nonce store by design.
"""
from __future__ import annotations

import hashlib
import hmac
import time

from .tenants import Tenant

_DUMMY_SECRET = "0" * 64


def _canonical(timestamp, method, path, query, body):
    body_hash = hashlib.sha256(body).hexdigest()
    return f"{timestamp}\n{method}\n{path}\n{query}\n{body_hash}"


def sign(secret, timestamp, method, path, query, body):
    msg = _canonical(timestamp, method, path, query, body)
    return hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


def verify(store, headers, method, path, query, body, *, now=None, skew_s=300):
    """Return the authenticated Tenant, or None. Every failure returns None;
    the caller logs the cause and returns a single generic 401 body. A dummy
    HMAC runs for unknown key ids so timing does not reveal key existence."""
    h = {k.lower(): v for k, v in headers.items()}
    key_id = h.get("x-gapi-key")
    ts_raw = h.get("x-gapi-timestamp")
    sig = h.get("x-gapi-signature")
    if not key_id or not ts_raw or not sig:
        return None
    try:
        ts = int(ts_raw)
    except (TypeError, ValueError):
        return None
    if now is None:
        now = int(time.time())
    if abs(now - ts) > skew_s:
        return None
    tenant = store.get_tenant_by_key(key_id)
    secret = tenant.secret if tenant is not None else _DUMMY_SECRET
    expected = sign(secret, ts, method, path, query, body)
    if not hmac.compare_digest(expected, sig):
        return None
    return tenant