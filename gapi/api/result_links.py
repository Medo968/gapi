"""Task 11 -- Student result link API routes.

Endpoints:
- POST   /v1/students/{submission_id}/result-link   (tenant auth, 10/min/tenant)
- GET    /v1/student-results/{raw_token}            (token IS auth, 1 req/2s/token)
- DELETE /v1/students/{submission_id}/result-links  (tenant auth, revoke all)

Rate limits are per-worker in-memory; document this in deploy/README.md.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..result_links import mint_student_result_token, verify_student_result_token
from ..tenants import Tenant, namespaced

_DEFAULT_TTL_SECONDS = 86400 * 90
_MAX_TTL_SECONDS = 86400 * 180
_MINT_LIMIT_PER_MIN = 10
_FETCH_COOLDOWN_S = 2.0


class MintResultLinkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ttl_seconds: int = Field(default=_DEFAULT_TTL_SECONDS, ge=1, le=_MAX_TTL_SECONDS)


def create_result_links_router(
    store,
    *,
    current_tenant,
    result_link_secret: str | None,
    tenant_auth: bool = False,
    clock=None,
) -> APIRouter:
    router = APIRouter(tags=["result-links"])
    _clock = clock if clock is not None else time.time
    # Per-worker in-memory rate limiters
    _mint_hits: dict[str, deque[float]] = {}
    _fetch_last: dict[str, float] = {}

    @router.post("/v1/students/{submission_id}/result-link")
    def mint_link(
        submission_id: str,
        body: MintResultLinkRequest | None = None,
        tenant: Tenant = Depends(current_tenant),
    ) -> dict[str, Any]:
        if result_link_secret is None:
            raise HTTPException(status_code=503, detail="result link minting disabled")

        now_ts = float(_clock())
        hits = _mint_hits.setdefault(tenant.tenant_id, deque())
        cutoff = now_ts - 60.0
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) >= _MINT_LIMIT_PER_MIN:
            raise HTTPException(status_code=429, detail="mint rate limit exceeded")
        hits.append(now_ts)

        stored_id = namespaced(tenant.tenant_id, submission_id) if tenant_auth else submission_id
        full = store.get_submission_full(stored_id)
        if full is None:
            raise HTTPException(status_code=404, detail="submission not found")

        question = store.get_question(tenant.tenant_id, full["question_id"]) if hasattr(store, "get_question") else None
        if question is None:
            raise HTTPException(status_code=404, detail="question not registered")

        ttl = body.ttl_seconds if body is not None else _DEFAULT_TTL_SECONDS
        now_dt = datetime.fromtimestamp(now_ts, timezone.utc)
        raw_token, record = mint_student_result_token(
            store,
            tenant_id=tenant.tenant_id,
            submission_id=stored_id,
            student_id=full["student_id"],
            exam_id=question.exam_id,
            question_id=full["question_id"],
            ttl_seconds=ttl,
            secret=result_link_secret,
            now=now_dt,
        )
        return {
            "token": raw_token,
            "expires_at": record["expires_at"],
            "url": f"/v1/student-results/{raw_token}",
        }

    @router.get("/v1/student-results/{raw_token}")
    def fetch_student_result(raw_token: str) -> dict[str, Any]:
        if result_link_secret is None:
            raise HTTPException(status_code=503, detail="result link verification disabled")

        now_ts = float(_clock())
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        last = _fetch_last.get(token_hash)
        if last is not None and (now_ts - last) < _FETCH_COOLDOWN_S:
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        _fetch_last[token_hash] = now_ts

        now_dt = datetime.fromtimestamp(now_ts, timezone.utc)
        record = verify_student_result_token(
            store,
            raw_token,
            secret=result_link_secret,
            now=now_dt,
        )
        if record is None:
            raise HTTPException(status_code=404, detail="invalid or expired token")

        grade = store.get_grade(record["submission_id"])
        if grade is None:
            raise HTTPException(status_code=404, detail="result not ready")

        store.increment_student_result_token_usage(record["token_hash"], now_dt.isoformat())
        return {
            "submission_id": record["submission_id"],
            "student_id": record["student_id"],
            "question_id": record["question_id"],
            "grade": grade.model_dump(mode="json"),
        }

    @router.delete("/v1/students/{submission_id}/result-links")
    def revoke_links(
        submission_id: str,
        tenant: Tenant = Depends(current_tenant),
    ) -> dict[str, Any]:
        stored_id = namespaced(tenant.tenant_id, submission_id) if tenant_auth else submission_id
        now_iso = datetime.fromtimestamp(float(_clock()), timezone.utc).isoformat()
        tokens = store.list_student_result_tokens(
            tenant_id=tenant.tenant_id,
            submission_id=stored_id,
            limit=1000,
        )
        revoked = 0
        for tok in tokens:
            if store.revoke_student_result_token(tok["token_hash"], now_iso):
                revoked += 1
        return {"revoked": revoked}

    return router
