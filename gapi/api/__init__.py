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
from pydantic import BaseModel, Field

from ..schema import Submission
from ..store import SubmissionStore


class SubmissionBatch(BaseModel):
    model_config = {"extra": "forbid"}
    submissions: list[Submission] = Field(min_length=1)


def create_app(store: SubmissionStore) -> FastAPI:
    """Build the FastAPI app around a SubmissionStore.

    Every endpoint is a thin wrapper: enqueue is idempotent, reads are
    store lookups, no LLM calls, no routing, no scoring. The hourly grader
    reads pending rows via store.pending_grouped() and writes back via
    store.save_grade().
    """
    app = FastAPI(title="GAPI ingest", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict:
        if not store.ping():
            raise HTTPException(status_code=503, detail="store not ready")
        return {"status": "ready"}

    @app.post("/v1/submissions", status_code=202)
    def submit(batch: SubmissionBatch) -> dict:
        accepted: list[str] = []
        duplicates: list[str] = []
        for sub in batch.submissions:
            if store.enqueue(sub):
                accepted.append(sub.submission_id)
            else:
                duplicates.append(sub.submission_id)
        return {"accepted": accepted, "duplicates": duplicates}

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
