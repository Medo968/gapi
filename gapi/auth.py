"""Phase 2 task 10 - bearer token auth.

Optional API auth for the ingest layer. When api_token is None (default), no
auth check happens (dev / offline / tests). When api_token is set, every
non-health endpoint requires Authorization: Bearer <token>.

Health endpoints (/healthz, /readyz) are always open so the load balancer
probe keeps working.

The scheme (Bearer) is case-insensitive; the token is compared exactly.
"""

from __future__ import annotations


def check_bearer(authorization: str | None, expected_token: str | None) -> bool:
    """Return True if the request is authorised.

    expected_token is None  -> no auth configured, allow everything.
    expected_token is set   -> header must be exactly 'Bearer <token>'
                               (scheme case-insensitive, token exact match).
    """
    if expected_token is None:
        return True
    if not authorization:
        return False
    parts = authorization.split(" ")
    if len(parts) != 2:
        return False
    scheme, token = parts
    if scheme.lower() != "bearer":
        return False
    return token == expected_token
