"""Phase 2 task 2 - FastAPI ingest layer.

Thin HTTP surface over SubmissionStore. No model calls, no Pipeline import,
no business logic: submit -> pending, query -> status, read -> Grade.

    from gapi.api import create_app
    app = create_app(store)
    uvicorn.run(app, host="0.0.0.0", port=8000)

Production wiring (uvicorn factory, env-driven store) lives in the deploy
scripts, not here - this module must stay import-safe for tests.

SYNTHETIC test data only (rule 9).
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from ..auth import check_bearer
from ..observability import Metrics, metrics_text
from ..schema import Submission
from ..store import SubmissionStore
from .. import wal as _wal


class SubmissionBatch(BaseModel):
    model_config = {"extra": "forbid"}
    submissions: list[Submission] = Field(min_length=1)

    @field_validator("submissions")
    @classmethod
    def _limit_batch_items(cls, v):
        from ..config import ConfigError, max_batch_items_from_env
        try:
            limit = max_batch_items_from_env()
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc
        if len(v) > limit:
            raise ValueError(
                f"batch has {len(v)} items, max is {limit} (GAPI_MAX_BATCH_ITEMS)"
            )
        return v


def create_app(store: SubmissionStore, *, wal_root=None, api_token=None, metrics=None, max_request_bytes=None, max_answer_chars=None, known_question_ids=None) -> FastAPI:
    """Build the FastAPI app around a SubmissionStore.

    Every endpoint is a thin wrapper: enqueue is idempotent, reads are
    store lookups, no LLM calls, no routing, no scoring. The hourly grader
    reads pending rows via store.pending_grouped() and writes back via
    store.save_grade().

    When wal_root is given, every POST is written to the local WAL BEFORE
    store.enqueue() so a crash between the two is recoverable via
    wal.replay_into_store(). Without wal_root the endpoint still works and
    the WAL layer is skipped (tests / offline runs).
    """
    app = FastAPI(title="GAPI ingest", version="0.1.0")

    if api_token is not None:
        @app.middleware("http")
        async def _require_bearer(request, call_next):
            # Health endpoints stay open so the load balancer probe keeps working.
            if request.url.path in ("/healthz", "/readyz", "/metrics"):
                return await call_next(request)
            auth_header = request.headers.get("authorization")
            if not check_bearer(auth_header, api_token):
                return JSONResponse(
                    {"detail": "unauthorized"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return await call_next(request)

    if max_request_bytes is not None:
        @app.middleware("http")
        async def _limit_body_size(request, call_next):
            # Only inspect the Content-Length header ? never read the body here.
            # A size check must happen BEFORE any bytes are buffered in memory,
            # otherwise the check itself becomes the memory bomb.
            if request.method in ("POST", "PUT", "PATCH"):
                cl = request.headers.get("content-length")
                if cl is None:
                    # Chunked transfer encoding ? no declared size, can't check.
                    # Reject so a client cannot bypass the limit by streaming.
                    return JSONResponse(
                        {"detail": "Content-Length required for POST/PUT/PATCH"},
                        status_code=411,
                    )
                try:
                    size = int(cl)
                except ValueError:
                    return JSONResponse(
                        {"detail": "invalid Content-Length header"},
                        status_code=400,
                    )
                if size > max_request_bytes:
                    return JSONResponse(
                        {"detail": (
                            f"request body {size} bytes exceeds limit "
                            f"{max_request_bytes} (see GAPI_MAX_REQUEST_BYTES)"
                        )},
                        status_code=413,
                    )
            return await call_next(request)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict:
        if not store.ping():
            raise HTTPException(status_code=503, detail="store not ready")
        return {"status": "ready"}

    if metrics is not None:
        @app.get("/metrics")
        def metrics_endpoint():
            return PlainTextResponse(
                metrics_text(metrics),
                media_type="text/plain; version=0.0.4",
            )

    # H1: per-item answer length cap. None -> the settings default (8000).
    effective_max_answer_chars = 8000 if max_answer_chars is None else max_answer_chars

    @app.post("/v1/submissions", status_code=202)
    def submit(batch: SubmissionBatch) -> dict:
        accepted: list[str] = []
        duplicates: list[str] = []
        rejected: list[dict] = []
        for sub in batch.submissions:
            if metrics is not None:
                metrics.inc("submissions_received")
            # H1: validate BEFORE the WAL and the store. Rejected items never
            # reach either, so they cost nothing and never sit pending. An
            # empty answer is valid (it grades as zero).
            if len(sub.answer) > effective_max_answer_chars:
                rejected.append(
                    {"submission_id": sub.submission_id, "reason": "answer_too_long"}
                )
                continue
            if known_question_ids is not None and sub.question_id not in known_question_ids:
                rejected.append(
                    {"submission_id": sub.submission_id, "reason": "unknown_question"}
                )
                continue
            if wal_root is not None:
                # Write-ahead: append to the local WAL BEFORE the store insert.
                # A crash between the two is recoverable via replay_into_store.
                # Every POST is logged, including duplicates: the store's
                # uniqueness check is what dedups, not the WAL.
                _wal.append_submission(wal_root, sub)
            if store.enqueue(sub):
                accepted.append(sub.submission_id)
            else:
                duplicates.append(sub.submission_id)
        return {"accepted": accepted, "duplicates": duplicates, "rejected": rejected}

    @app.get("/v1/submissions/{submission_id}")
    def submission_status(submission_id: str) -> dict:
        status = store.get_status(submission_id)
        if status is None:
            raise HTTPException(status_code=404, detail="submission not found")
        return {"submission_id": submission_id, "status": status}

    @app.get("/v1/grades/{submission_id}")
    def grade(submission_id: str) -> dict:
        g = store.get_grade(submission_id)
        if g is None:
            raise HTTPException(status_code=404, detail="grade not found")
        return g.model_dump(mode="json")

    return app
