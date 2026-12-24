"""Task 11 -- Signed, unguessable, expiring student result links.

Token format:
    base64url(nonce_16_bytes) + "." + base64url(hmac_sha256(secret, nonce + "\\n" + submission_id + "\\n" + tenant_id))

The database stores only ``sha256(raw_token)`` in ``token_hash``. Verification
checks BOTH the hashed database row (existence, revocation, expiry) AND the
HMAC binding over ``(nonce, submission_id, tenant_id)`` so:
- A DB leak alone cannot forge valid tokens without the secret.
- A secret leak alone cannot retarget a token to a different submission or tenant.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes | None:
    try:
        pad = "=" * (-len(text) % 4)
        return base64.urlsafe_b64decode((text + pad).encode("ascii"))
    except Exception:
        return None


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _sign(secret: str, nonce: bytes, submission_id: str, tenant_id: str) -> bytes:
    msg = nonce + f"\n{submission_id}\n{tenant_id}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).digest()


def _parse_iso_utc(value: str | datetime) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def mint_student_result_token(
    store,
    *,
    tenant_id: str,
    submission_id: str,
    student_id: str,
    exam_id: str,
    question_id: str,
    ttl_seconds: int = 86400 * 90,
    secret: str,
    now: datetime | None = None,
) -> tuple[str, dict]:
    """Mint and persist a signed student result token.

    Returns ``(raw_token, token_record)``. The raw token is only returned here
    and is never stored in the database.
    """
    if not secret:
        raise ValueError("secret is required to mint student result tokens")
    if ttl_seconds < 1:
        raise ValueError("ttl_seconds must be >= 1")
    now_dt = now if now is not None else datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    expires_dt = now_dt + timedelta(seconds=int(ttl_seconds))

    nonce = secrets.token_bytes(16)
    mac = _sign(secret, nonce, submission_id, tenant_id)
    raw_token = f"{_b64u_encode(nonce)}.{_b64u_encode(mac)}"
    token_hash = _hash_token(raw_token)
    issued_iso = now_dt.isoformat()
    expires_iso = expires_dt.isoformat()

    store.save_student_result_token(
        token_hash=token_hash,
        submission_id=submission_id,
        tenant_id=tenant_id,
        student_id=student_id,
        exam_id=exam_id,
        question_id=question_id,
        issued_at=issued_iso,
        expires_at=expires_iso,
    )
    record = {
        "token_hash": token_hash,
        "submission_id": submission_id,
        "tenant_id": tenant_id,
        "student_id": student_id,
        "exam_id": exam_id,
        "question_id": question_id,
        "issued_at": issued_iso,
        "expires_at": expires_iso,
        "revoked_at": None,
        "used_count": 0,
        "last_used_at": None,
    }
    return raw_token, record


def verify_student_result_token(
    store,
    raw_token: str,
    *,
    secret: str,
    now: datetime | None = None,
) -> dict | None:
    """Verify a raw student result token. Returns the token record or None."""
    if not secret or not raw_token:
        return None
    parts = raw_token.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    nonce = _b64u_decode(parts[0])
    supplied_mac = _b64u_decode(parts[1])
    if nonce is None or supplied_mac is None or len(nonce) != 16:
        return None

    token_hash = _hash_token(raw_token)
    record = store.get_student_result_token(token_hash)
    if record is None:
        return None
    if record.get("revoked_at") is not None:
        return None

    now_dt = now if now is not None else datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    expires_dt = _parse_iso_utc(record["expires_at"])
    if expires_dt is None or now_dt > expires_dt:
        return None

    expected_mac = _sign(secret, nonce, record["submission_id"], record["tenant_id"])
    if not hmac.compare_digest(expected_mac, supplied_mac):
        return None
    return record
