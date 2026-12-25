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

import base64
import hmac
import logging
import math

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from ..auth import check_bearer
from ..observability import Metrics, metrics_text
from ..schema import Submission
from ..store import SubmissionStore
from ..tenant_auth import verify
from datetime import datetime, timezone, timedelta

from ..ratelimit import TokenBucket
from ..tenants import Tenant, content_hash, namespaced, split_namespaced
from .. import wal as _wal

logger = logging.getLogger("gapi.api")
_DEFAULT_TENANT = Tenant(tenant_id="default", name="default", key_id="", secret="")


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


def _encode_cursor(graded_at, submission_id):
    return base64.urlsafe_b64encode(f"{graded_at}|{submission_id}".encode("utf-8")).decode("ascii")


def _decode_cursor(cursor):
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        ga, sid = raw.split("|", 1)
        if not ga or not sid:
            raise ValueError("empty cursor part")
        return (ga, sid)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="malformed cursor")

def create_app(store: SubmissionStore, *, wal_root=None, api_token=None, metrics=None, max_request_bytes=None, max_answer_chars=None, known_question_ids=None, require_registered_questions=False, tenant_auth=False, auth_skew_s=300, metrics_token=None, pause_file=None, clock=None, admin_token: str | None = None, result_link_secret: str | None = None) -> FastAPI:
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
    if clock is None:
        import time as _time_mod
        clock = _time_mod.time
    _buckets = {}
    from ..ratelimit import build_redis_client_from_env
    _redis_rl = build_redis_client_from_env()

    if pause_file is not None:
        @app.middleware("http")
        async def _check_pause_file(request, call_next):
            if request.method in ("PUT", "PATCH", "DELETE") or (
                request.method == "POST" and request.url.path == "/v1/submissions"
            ):
                import os
                if os.path.exists(pause_file):
                    return JSONResponse(
                        {"detail": "global pause file present"},
                        status_code=503,
                        headers={"Retry-After": "60"},
                    )
            return await call_next(request)

    if not tenant_auth:
        logger.warning(
            "GAPI tenant auth is OFF: requests are not tenant-isolated (legacy mode)"
        )

    async def _current_tenant(request: Request) -> Tenant:
        # Dependency (not middleware) so the handler can still read the body:
        # request.body() caches the bytes for FastAPI's model parsing.
        if not tenant_auth:
            return _DEFAULT_TENANT
        body = await request.body()
        tenant = await run_in_threadpool(
            verify, store, request.headers, request.method,
            request.url.path, request.url.query, body, now=int(clock()), skew_s=auth_skew_s,
        )
        if tenant is None:
            logger.warning("tenant auth failed for %s %s", request.method, request.url.path)
            raise HTTPException(status_code=401, detail="unauthorized")
        return tenant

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
        def metrics_endpoint(request: Request):
            if metrics_token is not None:
                auth = request.headers.get("authorization")
                ok = False
                if auth:
                    parts = auth.split(" ")
                    if len(parts) == 2 and parts[0].lower() == "bearer":
                        ok = hmac.compare_digest(parts[1], metrics_token)
                if not ok:
                    raise HTTPException(status_code=401, detail="unauthorized")
            return PlainTextResponse(
                metrics_text(metrics),
                media_type="text/plain; version=0.0.4",
            )

    # H1: per-item answer length cap. None -> the settings default (8000).
    effective_max_answer_chars = 8000 if max_answer_chars is None else max_answer_chars

    @app.post("/v1/submissions", status_code=202)
    def submit(batch: SubmissionBatch, tenant: Tenant = Depends(_current_tenant)):
        if hasattr(store, "is_global_paused") and store.is_global_paused():
            raise HTTPException(status_code=503, detail="global pause")
        if tenant.paused:
            raise HTTPException(status_code=403, detail="tenant paused")
        if tenant_auth and tenant.rate_per_s is not None:
            burst = max(1, math.ceil(tenant.rate_per_s)) if tenant.burst is None else tenant.burst
            cost = len(batch.submissions)
            if cost > burst:
                return JSONResponse(
                    {"detail": "batch exceeds tenant burst"},
                    status_code=413,
                )
            b = _buckets.get(tenant.tenant_id)
            if b is None or b.rate_per_s != tenant.rate_per_s or b.burst != burst:
                if _redis_rl is not None:
                    from ..ratelimit import RedisTokenBucket
                    b = RedisTokenBucket(_redis_rl, tenant.tenant_id, tenant.rate_per_s, burst, clock=clock)
                else:
                    b = TokenBucket(tenant.rate_per_s, burst, clock=clock)
                _buckets[tenant.tenant_id] = b
            wait = b.check(cost)
            if wait > 0:
                return JSONResponse(
                    {"detail": "rate limit exceeded"},
                    status_code=429,
                    headers={"Retry-After": str(wait)},
                )
        accepted: list[str] = []
        duplicates: list[str] = []
        conflicts: list[str] = []
        rejected: list[dict] = []
        day = datetime.fromtimestamp(clock(), timezone.utc).strftime("%Y-%m-%d")
        # H1: validate all items BEFORE the WAL and the store.
        valid = []
        question_lookup: dict[str, object] = {}
        exam_box_lookup: dict[str, object] = {}
        for sub in batch.submissions:
            if metrics is not None:
                metrics.inc("submissions_received")
            client_id = sub.submission_id
            if len(sub.answer) > effective_max_answer_chars:
                rejected.append({"submission_id": client_id, "reason": "answer_too_long"})
                continue
            q_obj = None
            q_checked = False
            if known_question_ids is not None:
                if sub.question_id not in known_question_ids:
                    rejected.append({"submission_id": client_id, "reason": "unknown_question"})
                    continue
            elif require_registered_questions and tenant_auth and hasattr(store, "get_question"):
                if sub.question_id not in question_lookup:
                    question_lookup[sub.question_id] = store.get_question(tenant.tenant_id, sub.question_id)
                q_obj = question_lookup[sub.question_id]
                q_checked = True
                if q_obj is None:
                    rejected.append({"submission_id": client_id, "reason": "unknown_question"})
                    continue
            if hasattr(store, "get_question") and hasattr(store, "get_exam_box"):
                if not q_checked:
                    if sub.question_id not in question_lookup:
                        question_lookup[sub.question_id] = store.get_question(tenant.tenant_id, sub.question_id)
                    q_obj = question_lookup[sub.question_id]
                if q_obj is not None:
                    eid = q_obj.exam_id
                    if eid not in exam_box_lookup:
                        exam_box_lookup[eid] = store.get_exam_box(tenant.tenant_id, eid)
                    eb = exam_box_lookup[eid]
                    if eb is not None and eb.is_paused:
                        rejected.append({"submission_id": client_id, "reason": "exam_paused"})
                        continue
            ch = content_hash(sub.student_id, sub.question_id, sub.answer)
            valid.append((client_id, sub, ch))
        # H6a: batch WAL (one fsync)
        if valid and wal_root is not None:
            wal_items = []
            for cid, sub, ch in valid:
                if tenant_auth:
                    sid = namespaced(tenant.tenant_id, cid)
                    tid = tenant.tenant_id
                else:
                    sid = sub.submission_id
                    tid = "default"
                wal_items.append({
                    "submission_id": sid, "student_id": sub.student_id,
                    "question_id": sub.question_id, "answer": sub.answer,
                    "tenant_id": tid, "content_hash": ch,
                    **({"day": day} if tenant_auth else {}),
                })
            _wal.append_submissions(wal_root, wal_items)
        # H6a: batch store (one transaction); 503 on failure
        if valid:
            if tenant_auth:
                store_items = [
                    (
                        Submission(
                            submission_id=namespaced(tenant.tenant_id, cid),
                            student_id=sub.student_id,
                            question_id=sub.question_id,
                            answer=sub.answer,
                        ),
                        tenant.tenant_id, ch, day, len(sub.answer),
                        tenant.daily_answer_limit, tenant.daily_char_limit,
                    )
                    for cid, sub, ch in valid
                ]
            else:
                store_items = [(sub, "default", ch) for cid, sub, ch in valid]
            try:
                statuses = store.enqueue_many_checked(store_items)
            except Exception as exc:
                logger.exception("store enqueue failed after WAL: %s", exc)
                return JSONResponse(
                    {"detail": "store unavailable"},
                    status_code=503,
                    headers={"Retry-After": "5"},
                )
            for (cid, sub, ch), status in zip(valid, statuses):
                if status == "accepted":
                    accepted.append(cid)
                elif status == "duplicate":
                    duplicates.append(cid)
                elif status == "daily_limit":
                    rejected.append({"submission_id": cid, "reason": "daily_limit"})
                else:
                    conflicts.append(cid)
        if rejected and not accepted:
            if all(r["reason"] == "daily_limit" for r in rejected):
                now_dt = datetime.fromtimestamp(clock(), timezone.utc)
                tomorrow = (now_dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                retry = max(1, int((tomorrow - now_dt).total_seconds()))
                return JSONResponse(
                    {"accepted": accepted, "duplicates": duplicates, "conflicts": conflicts, "rejected": rejected},
                    status_code=429,
                    headers={"Retry-After": str(retry)},
                )
        return {"accepted": accepted, "duplicates": duplicates, "conflicts": conflicts, "rejected": rejected}

    @app.get("/v1/submissions/{submission_id}")
    def submission_status(submission_id: str, tenant: Tenant = Depends(_current_tenant)) -> dict:
        stored_id = namespaced(tenant.tenant_id, submission_id) if tenant_auth else submission_id
        status = store.get_status(stored_id)
        if status is None:
            raise HTTPException(status_code=404, detail="submission not found")
        return {"submission_id": submission_id, "status": status}

    # H9 ordering invariant: with the single writer (H8 advisory lock), commit
    # order equals graded_at order, so a client resuming from its cursor never
    # misses a row. Rows rewritten later (regrade/override) reappear with a newer
    # graded_at. SQLite graded_at has one-second resolution; the submission_id
    # tie-break keeps keyset pagination exact.
    @app.get("/v1/grades")
    def list_grades(cursor: str | None = None, limit: int = 1000, tenant: Tenant = Depends(_current_tenant)):
        if not 1 <= limit <= 5000:
            raise HTTPException(status_code=400, detail="limit must be 1..5000")
        after = _decode_cursor(cursor) if cursor else None
        rows = store.grades_page(tenant.tenant_id, after=after, limit=limit + 1)
        has_more = len(rows) > limit
        rows = rows[:limit]
        grades = []
        for graded_at, g in rows:
            out = g.model_dump(mode="json")
            out["submission_id"] = split_namespaced(g.submission_id)[1]
            grades.append(out)
        if rows:
            nxt = _encode_cursor(rows[-1][0], rows[-1][1].submission_id)
        else:
            nxt = cursor or ""
        return {"grades": grades, "next": nxt, "has_more": has_more}

    @app.post("/v1/grades/lookup")
    def lookup_grades(payload: dict, tenant: Tenant = Depends(_current_tenant)):
        ids = payload.get("submission_ids")
        if not isinstance(ids, list) or len(ids) > 1000 or not all(isinstance(x, str) for x in ids):
            raise HTTPException(status_code=400, detail="submission_ids must be a list of up to 1000 strings")
        stored = [namespaced(tenant.tenant_id, cid) if tenant_auth else cid for cid in ids]
        result = store.grades_lookup(tenant.tenant_id, stored)
        grades, pending, unknown = [], [], []
        for cid, sid in zip(ids, stored):
            if sid not in result:
                unknown.append(cid)
            elif result[sid] is None:
                pending.append(cid)
            else:
                out = result[sid].model_dump(mode="json")
                out["submission_id"] = cid
                grades.append(out)
        return {"grades": grades, "pending": pending, "unknown": unknown}

    @app.get("/v1/grades/{submission_id}")
    def grade(submission_id: str, tenant: Tenant = Depends(_current_tenant)) -> dict:
        stored_id = namespaced(tenant.tenant_id, submission_id) if tenant_auth else submission_id
        g = store.get_grade(stored_id)
        if g is None:
            raise HTTPException(status_code=404, detail="grade not found")
        out = g.model_dump(mode="json")
        out["submission_id"] = submission_id
        return out

    # ---- GAPISP v2.0 Task 4: exam box & question registration ----

    @app.post("/v1/exams")
    def create_exam(payload: dict, tenant: Tenant = Depends(_current_tenant)):
        from ..registration import register_exam_box
        try:
            saved = register_exam_box(store, tenant.tenant_id, payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return saved.model_dump(mode="json")

    @app.get("/v1/exams")
    def list_exams(tenant: Tenant = Depends(_current_tenant)):
        return {"exams": [c.model_dump(mode="json") for c in store.list_exam_boxes(tenant.tenant_id)]}

    @app.get("/v1/exams/{exam_id}")
    def get_exam(exam_id: str, tenant: Tenant = Depends(_current_tenant)):
        cfg = store.get_exam_box(tenant.tenant_id, exam_id)
        if cfg is None:
            raise HTTPException(status_code=404, detail="exam box not found")
        return cfg.model_dump(mode="json")

    @app.patch("/v1/exams/{exam_id}")
    def patch_exam(exam_id: str, payload: dict, tenant: Tenant = Depends(_current_tenant)):
        from ..registration import update_exam_box
        try:
            saved = update_exam_box(store, tenant.tenant_id, exam_id, payload)
        except KeyError:
            raise HTTPException(status_code=404, detail="exam box not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return saved.model_dump(mode="json")

    def _collect_exam_student_results(tenant_id: str, exam_id: str, only_student_id: str | None = None):
        questions = store.list_questions(tenant_id=tenant_id, exam_id=exam_id) if hasattr(store, "list_questions") else []
        exam_qids = {q.question_id for q in questions}
        max_by_q = {
            q.question_id: float(sum(item.points for item in q.items if getattr(item, "polarity", "add") == "add"))
            for q in questions
        }

        students: dict[str, dict] = {}
        rows: list[tuple[str, str, str, object]] = []
        if exam_qids and hasattr(store, "list_exam_grades"):
            rows = store.list_exam_grades(tenant_id, exam_qids, student_id=only_student_id)
        elif exam_qids and only_student_id is not None and hasattr(store, "get_student_question_grades"):
            rows = [
                (ga, only_student_id, qid, g)
                for ga, qid, g in store.get_student_question_grades(tenant_id, only_student_id, exam_qids)
            ]
        else:
            # Fallback for minimal mock stores without JOIN helpers.
            all_grades = []
            after = None
            while True:
                page = store.grades_page(tenant_id, after=after, limit=1000)
                if not page:
                    break
                all_grades.extend(page)
                if len(page) < 1000:
                    break
                after = (page[-1][0], page[-1][1].submission_id)
            for graded_at, g in all_grades:
                full = store.get_submission_full(g.submission_id) if hasattr(store, "get_submission_full") else None
                sub_qid = (full or {}).get("question_id")
                sub_student = (full or {}).get("student_id")
                if exam_qids and sub_qid not in exam_qids:
                    continue
                if not sub_student:
                    continue
                if only_student_id is not None and sub_student != only_student_id:
                    continue
                rows.append((graded_at, sub_student, sub_qid, g))

        for graded_at, sub_student, sub_qid, g in rows:
            entry = students.setdefault(sub_student, {
                "student_id": sub_student,
                "exam_id": exam_id,
                "total_score": 0.0,
                "max_score": 0.0,
                "graded_count": 0,
                "review_count": 0,
                "answers": [],
            })
            out = g.model_dump(mode="json")
            out["submission_id"] = split_namespaced(g.submission_id)[1]
            out["question_id"] = sub_qid
            out["graded_at"] = graded_at
            entry["answers"].append(out)
            entry["total_score"] += float(g.score)
            entry["max_score"] += float(g.max_score if g.max_score > 0 else max_by_q.get(sub_qid, 0.0))
            entry["graded_count"] += 1
            if g.status == "review":
                entry["review_count"] += 1

        results = []
        expected_q_count = len(exam_qids)
        for st in students.values():
            st["total_score"] = round(st["total_score"], 4)
            st["max_score"] = round(st["max_score"], 4)
            st["percent"] = round((st["total_score"] / st["max_score"]) * 100.0, 2) if st["max_score"] > 0 else 0.0
            st["pending_count"] = max(0, expected_q_count - st["graded_count"]) if expected_q_count else 0
            st["status"] = (
                "complete" if expected_q_count and st["graded_count"] >= expected_q_count and st["review_count"] == 0
                else ("review" if st["review_count"] > 0 else ("partial" if st["pending_count"] > 0 else "complete"))
            )
            st["answers"].sort(key=lambda a: (a.get("question_id") or "", a.get("submission_id") or ""))
            results.append(st)
        results.sort(key=lambda r: r["student_id"])
        return results, expected_q_count

    @app.get("/v1/exams/{exam_id}/results")
    def get_exam_results_by_student(exam_id: str, tenant: Tenant = Depends(_current_tenant)):
        """Return full graded exam results grouped student by student."""
        students, expected_q_count = _collect_exam_student_results(tenant.tenant_id, exam_id)
        return {
            "exam_id": exam_id,
            "tenant_id": tenant.tenant_id,
            "question_count": expected_q_count,
            "student_count": len(students),
            "students": students,
        }

    @app.get("/v1/exams/{exam_id}/students/{student_id}/grades")
    def get_student_exam_grades(exam_id: str, student_id: str, tenant: Tenant = Depends(_current_tenant)):
        """Return all graded answers for one student across an entire exam."""
        students, expected_q_count = _collect_exam_student_results(
            tenant.tenant_id, exam_id, only_student_id=student_id
        )
        if not students:
            raise HTTPException(status_code=404, detail="no graded submissions found for this student in this exam")
        return {
            "tenant_id": tenant.tenant_id,
            "question_count": expected_q_count,
            **students[0],
        }

    @app.post("/v1/questions")
    def create_question(payload: dict, tenant: Tenant = Depends(_current_tenant)):
        from ..registration import register_question, RubricVersionRequired
        from ..schema import Question as _Question
        try:
            q = _Question.model_validate(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        try:
            saved = register_question(store, tenant.tenant_id, q)
        except RubricVersionRequired as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return saved.model_dump(mode="json")

    @app.get("/v1/questions")
    def list_questions_route(exam_id: str | None = None, tenant: Tenant = Depends(_current_tenant)):
        return {"questions": [
            q.model_dump(mode="json")
            for q in store.list_questions(tenant_id=tenant.tenant_id, exam_id=exam_id)
        ]}

    @app.get("/v1/questions/{question_id}")
    def get_question_route(question_id: str, tenant: Tenant = Depends(_current_tenant)):
        q = store.get_question(tenant.tenant_id, question_id)
        if q is None:
            raise HTTPException(status_code=404, detail="question not found")
        return q.model_dump(mode="json")

    @app.post("/v1/questions/{question_id}/calibration")
    def replace_calibration_route(question_id: str, payload: dict, tenant: Tenant = Depends(_current_tenant)):
        from ..registration import replace_calibration
        if "calibration" not in payload:
            raise HTTPException(status_code=400, detail="calibration field required")
        try:
            saved = replace_calibration(store, tenant.tenant_id, question_id, payload["calibration"])
        except KeyError:
            raise HTTPException(status_code=404, detail="question not found")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return saved.model_dump(mode="json")

    from .admin import create_admin_router
    app.include_router(create_admin_router(store, admin_token=admin_token))

    # ---- Remote MCP endpoint (Streamable HTTP JSON-RPC 2.0) ----
    # Lets Antigravity / Claude Code connect directly to the live server.
    @app.post("/mcp", include_in_schema=False)
    async def mcp_http_endpoint(request: Request):
        if not admin_token:
            raise HTTPException(status_code=503, detail="admin disabled")
        provided = request.headers.get("x-admin-token") or ""
        if not provided:
            auth = request.headers.get("authorization") or ""
            parts = auth.split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                provided = parts[1].strip()
        if not hmac.compare_digest(provided, admin_token):
            raise HTTPException(status_code=401, detail="unauthorized")
        try:
            msg = await request.json()
        except Exception as exc:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                status_code=400,
            )

        import httpx
        from ..mcp_server import handle_rpc_async

        async def _in_process_call(method: str, path: str, body: dict | None = None):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gapisp.internal") as client:
                resp = await client.request(
                    method,
                    path,
                    json=body,
                    headers={"X-Admin-Token": admin_token},
                    timeout=60.0,
                )
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code} on {method} {path}: {resp.text}")
            return resp.json() if resp.content else {}

        if isinstance(msg, list):
            out = []
            for item in msg:
                res = await handle_rpc_async(item, api_call=_in_process_call)
                if res is not None:
                    out.append(res)
            return JSONResponse(out)
        res = await handle_rpc_async(msg, api_call=_in_process_call)
        if res is None:
            return PlainTextResponse("", status_code=202)
        return JSONResponse(res)

    from .result_links import create_result_links_router
    app.include_router(create_result_links_router(
        store,
        current_tenant=_current_tenant,
        result_link_secret=result_link_secret,
        tenant_auth=tenant_auth,
        clock=clock,
    ))

    # ---- GAPISP v2.0 Task 6B: Teacher plane (rollups, review queue, override) ----

    def _encode_sub_cursor(submission_id: str) -> str:
        return base64.urlsafe_b64encode(submission_id.encode("utf-8")).decode("ascii")

    def _decode_sub_cursor(cursor: str) -> str:
        try:
            raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
            if not raw:
                raise ValueError("empty cursor")
            return raw
        except Exception:
            raise HTTPException(status_code=400, detail="malformed cursor")

    @app.get("/v1/rollups")
    def get_rollups(
        exam_id: str | None = None,
        question_id: str | None = None,
        tenant: Tenant = Depends(_current_tenant),
    ):
        return store.rollup_summary(tenant.tenant_id, exam_id=exam_id, question_id=question_id)

    @app.get("/v1/rollups/distribution")
    def get_rollup_distribution(
        question_id: str | None = None,
        buckets: int = 10,
        tenant: Tenant = Depends(_current_tenant),
    ):
        if not question_id or not question_id.strip():
            raise HTTPException(status_code=400, detail="question_id is required")
        if not 1 <= buckets <= 50:
            raise HTTPException(status_code=400, detail="buckets must be 1..50")
        return {
            "question_id": question_id,
            "buckets": store.score_distribution(tenant.tenant_id, question_id, buckets=buckets),
        }

    @app.get("/v1/review-queue")
    def get_review_queue(
        exam_id: str | None = None,
        question_id: str | None = None,
        limit: int = 100,
        cursor: str | None = None,
        tenant: Tenant = Depends(_current_tenant),
    ):
        if not 1 <= limit <= 1000:
            raise HTTPException(status_code=400, detail="limit must be 1..1000")
        after_sid = _decode_sub_cursor(cursor) if cursor else None
        rows = store.list_review_queue(
            tenant.tenant_id,
            exam_id=exam_id,
            question_id=question_id,
            limit=limit + 1,
            after_submission_id=after_sid,
        )
        has_more = len(rows) > limit
        rows = rows[:limit]
        next_cursor = _encode_sub_cursor(rows[-1]["submission_id"]) if has_more and rows else None
        return {"items": rows, "next_cursor": next_cursor, "has_more": has_more}

    @app.get("/v1/review-queue/{submission_id}")
    def get_review_queue_item(submission_id: str, tenant: Tenant = Depends(_current_tenant)):
        stored_id = namespaced(tenant.tenant_id, submission_id) if tenant_auth else submission_id
        full = store.get_submission_full(stored_id)
        if full is None:
            raise HTTPException(status_code=404, detail="submission not found")
        return full

    @app.post("/v1/review-queue/{submission_id}/override")
    def override_review_item(
        submission_id: str,
        payload: dict,
        tenant: Tenant = Depends(_current_tenant),
    ):
        # Teacher-plane identity is tenant-scoped today (HMAC auth is per-tenant).
        # Per-teacher authentication/identity is a follow-up; overrides are
        # attributed to teacher:{tenant_id} in the audit log.
        from ..config import Settings
        from ..overrides import apply_override
        from ..prompts import PROMPT_VERSION
        from ..store import open_cache

        item_ids = payload.get("item_ids")
        reason = payload.get("reason")
        if not isinstance(item_ids, list) or not all(isinstance(x, str) for x in item_ids):
            raise HTTPException(status_code=400, detail="item_ids must be a list of strings")
        if not isinstance(reason, str) or not reason.strip():
            raise HTTPException(status_code=400, detail="reason must be a non-empty string")

        stored_id = namespaced(tenant.tenant_id, submission_id) if tenant_auth else submission_id
        full = store.get_submission_full(stored_id)
        if full is None:
            raise HTTPException(status_code=404, detail="submission not found")
        if full["hash_form"] is None:
            raise HTTPException(
                status_code=409,
                detail="cannot override: submission has no hash_form (pre-migration-10 row)",
            )
        question = store.get_question(tenant.tenant_id, full["question_id"]) if hasattr(store, "get_question") else None
        if question is None:
            raise HTTPException(status_code=404, detail="question not registered")

        known_ids = set(question.item_ids)
        unknown = [x for x in item_ids if x not in known_ids]
        if unknown:
            raise HTTPException(status_code=400, detail=f"unknown item_ids: {unknown}")

        exam_box = store.get_exam_box(tenant.tenant_id, question.exam_id) if hasattr(store, "get_exam_box") else None
        grade_dict = full.get("grade")
        if grade_dict is not None:
            model = grade_dict["model"]
            provider = grade_dict["provider"]
            prompt_version = grade_dict["prompt_version"]
        elif exam_box is not None:
            model = exam_box.model_slug
            provider = exam_box.provider_primary
            prompt_version = PROMPT_VERSION
        else:
            env_settings = Settings.from_env()
            model = env_settings.model
            provider = env_settings.provider
            prompt_version = PROMPT_VERSION

        scope = exam_box.effective_cache_scope_value() if exam_box is not None else None
        # Audit is written by apply_override (Task 9); do not write a duplicate entry here.
        result = apply_override(
            store,
            open_cache(store),
            question,
            hash_form=full["hash_form"],
            item_ids=item_ids,
            teacher_id=f"teacher:{tenant.tenant_id}",
            reason=reason.strip(),
            model=model,
            provider=provider,
            prompt_version=prompt_version,
            scope=scope,
            trigger_backfill=True,
            tenant_id=tenant.tenant_id,
        )
        updated_grade = store.get_grade(stored_id)
        return {
            "override_id": result.override_id,
            "cache_key": result.cache_key,
            "cache_updated": result.cache_updated,
            "backfill_status": result.backfill_status,
            "backfill_total": result.backfill_total,
            "grade": updated_grade.model_dump(mode="json") if updated_grade is not None else None,
        }

    return app
