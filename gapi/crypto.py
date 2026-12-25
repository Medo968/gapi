"""Lightweight authenticated encryption at rest for dashboard-saved API keys.

Uses stdlib HMAC-SHA256 CTR stream cipher + Encrypt-then-MAC (no extra deps).
Ciphertexts carry the ``enc:v1:`` prefix so legacy plaintext values remain
readable until re-saved.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets

_PREFIX = "enc:v1:"


def _derive_key_material(secret: str | None = None) -> tuple[bytes, bytes]:
    raw = (
        secret
        or os.environ.get("GAPI_SECRET_KEY")
        or os.environ.get("GAPI_ADMIN_TOKEN")
        or "gapisp-dev-fallback-secret-key-change-me"
    ).encode("utf-8")
    enc_key = hashlib.sha256(b"gapisp:enc:v1:" + raw).digest()
    mac_key = hashlib.sha256(b"gapisp:mac:v1:" + raw).digest()
    return enc_key, mac_key


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_secret(plaintext: str, *, secret: str | None = None) -> str:
    """Encrypt a secret string and return an ``enc:v1:...`` token."""
    if not plaintext:
        return ""
    if plaintext.startswith(_PREFIX):
        return plaintext
    enc_key, mac_key = _derive_key_material(secret)
    nonce = secrets.token_bytes(16)
    pt_bytes = plaintext.encode("utf-8")
    ks = _keystream(enc_key, nonce, len(pt_bytes))
    ct_bytes = bytes(a ^ b for a, b in zip(pt_bytes, ks))
    tag = hmac.new(mac_key, nonce + ct_bytes, hashlib.sha256).digest()
    blob = base64.urlsafe_b64encode(nonce + tag + ct_bytes).decode("ascii")
    return f"{_PREFIX}{blob}"


def decrypt_secret(stored: str | None, *, secret: str | None = None) -> str:
    """Decrypt an ``enc:v1:...`` token (passes through legacy plaintext safely)."""
    if not stored:
        return ""
    if not stored.startswith(_PREFIX):
        return stored
    enc_key, mac_key = _derive_key_material(secret)
    try:
        raw = base64.urlsafe_b64decode(stored[len(_PREFIX) :].encode("ascii"))
    except Exception:
        return ""
    if len(raw) < 48:
        return ""
    nonce = raw[:16]
    tag = raw[16:48]
    ct_bytes = raw[48:]
    expected_tag = hmac.new(mac_key, nonce + ct_bytes, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        return ""
    ks = _keystream(enc_key, nonce, len(ct_bytes))
    pt_bytes = bytes(a ^ b for a, b in zip(ct_bytes, ks))
    return pt_bytes.decode("utf-8", errors="replace")
