"""Standalone example teacher exam site that integrates with GAPISP.

Demonstrates:
  - HMAC-SHA256 tenant signing (X-GAPI-Key, X-GAPI-Timestamp, X-GAPI-Signature)
  - Submitting student answers via POST /v1/submissions
  - Polling live grades via POST /v1/grades/lookup
  - Receiving student_exam_completed / grades.available webhooks at POST /webhooks/gapi

Run from D:\GAPISP:
  .\.venv\Scripts\python.exe -m uvicorn example_teacher_site.app:app --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "index.html"

GAPI_BASE_URL = os.environ.get("GAPI_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
GAPI_KEY_ID = os.environ.get("GAPI_KEY_ID", "").strip()
GAPI_SECRET = os.environ.get("GAPI_SECRET", "").strip()
GAPI_WEBHOOK_SECRET = os.environ.get("GAPI_WEBHOOK_SECRET", "").strip()
EXAM_ID = os.environ.get("EXAM_ID", "arabic-demo-exam-1").strip()
SITE_PORT = int(os.environ.get("SITE_PORT", "8080"))

DEFAULT_QUESTIONS: list[dict[str, Any]] = [
    {
        "question_id": "q1_mcq",
        "type": "mcq",
        "points": 2,
        "prompt": "اختر الإجابة الصحيحة: ما نوع الخبر في جملة (العلمُ نورٌ)؟",
        "options": ["مفرد", "جملة اسمية", "جملة فعلية", "شبه جملة"],
    },
    {
        "question_id": "q2_bool",
        "type": "bool",
        "points": 1,
        "prompt": "صح أم خطأ: الفاعل مرفوع دائماً.",
        "options": ["صح", "خطأ"],
    },
    {
        "question_id": "q3_essay",
        "type": "essay",
        "points": 4,
        "prompt": "أعرب كلمة (الطالبُ) في جملة: قرأ الطالبُ الكتابَ. واشرح السبب بإيجاز.",
        "options": [],
    },
]

# In-memory demo storage (kept intentionally simple for the example site).
_WEBHOOK_EVENTS: deque[dict[str, Any]] = deque(maxlen=5000)
_RECENT_SUBMISSIONS: deque[dict[str, Any]] = deque(maxlen=5000)


def sign_gapi_request(
    method: str,
    path: str,
    query: str,
    body: bytes,
    key_id: str,
    secret: str,
    timestamp: int | None = None,
) -> dict[str, str]:
    """Build GAPISP HMAC-SHA256 tenant auth headers.

    Matches gapi/tenant_auth.py canonical string:
      "{timestamp}\n{method}\n{path}\n{query}\n{sha256(body)}"
    """
    ts = str(int(time.time()) if timestamp is None else int(timestamp))
    body_hash = hashlib.sha256(body).hexdigest()
    canonical = f"{ts}\n{method.upper()}\n{path}\n{query}\n{body_hash}".encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return {
        "X-GAPI-Key": key_id,
        "X-GAPI-Timestamp": ts,
        "X-GAPI-Signature": sig,
    }


def _call_gapi(method: str, path: str, payload: dict[str, Any] | None = None, query: str = "") -> tuple[int, dict[str, Any]]:
    body = b"" if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers: dict[str, str] = {"Content-Type": "application/json; charset=utf-8"}
    if GAPI_KEY_ID and GAPI_SECRET:
        headers.update(sign_gapi_request(method, path, query, body, GAPI_KEY_ID, GAPI_SECRET))

    url = f"{GAPI_BASE_URL}{path}"
    if query:
        url = f"{url}?{query}"

    req = urllib.request.Request(url, data=body if method.upper() != "GET" else None, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except Exception:
            data = {"detail": raw or str(exc)}
        return exc.code, data
    except urllib.error.URLError as exc:
        return 502, {"detail": f"Could not reach GAPISP API at {GAPI_BASE_URL}: {exc.reason}"}


def _verify_webhook_signature(request: Request, body: bytes) -> bool:
    secret = GAPI_WEBHOOK_SECRET or GAPI_SECRET
    if not secret:
        return True
    sig = request.headers.get("x-gapi-signature", "")
    ts = request.headers.get("x-gapi-timestamp", "")
    if not sig:
        return False
    # Primary: GAPISP canonical HMAC-SHA256 format (matches gapi/webhooks.py).
    if ts:
        path = request.url.path
        query = request.url.query
        body_hash = hashlib.sha256(body).hexdigest()
        canonical = f"{ts}\n{request.method.upper()}\n{path}\n{query}\n{body_hash}".encode("utf-8")
        expected_canonical = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, expected_canonical):
            return True
    # Fallback: raw body HMAC for quick manual tests.
    expected_raw = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_raw)


class AnswerItem(BaseModel):
    question_id: str = Field(min_length=1, max_length=200)
    answer: str = Field(min_length=1, max_length=8000)


class ExamSubmitRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=120)
    student_name: str = Field(default="", max_length=120)
    answers: list[AnswerItem] = Field(min_length=1, max_length=100)


class ResultsLookupRequest(BaseModel):
    submission_ids: list[str] = Field(min_length=1, max_length=1000)


class SimulateRequest(BaseModel):
    students: list[ExamSubmitRequest] = Field(min_length=1, max_length=5000)
    chunk_size: int = Field(default=100, ge=1, le=500)


SITE_MCP_TOKEN = os.environ.get("SITE_MCP_TOKEN", "").strip()


app = FastAPI(title="Example Teacher Exam Site (GAPISP Side App)")


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return {
        "gapi_base_url": GAPI_BASE_URL,
        "exam_id": EXAM_ID,
        "signing_enabled": bool(GAPI_KEY_ID and GAPI_SECRET),
        "key_id_preview": GAPI_KEY_ID if GAPI_KEY_ID else None,
        "webhook_secret_enabled": bool(GAPI_WEBHOOK_SECRET),
        "questions": DEFAULT_QUESTIONS,
    }


@app.post("/api/submit")
def submit_exam(payload: ExamSubmitRequest) -> JSONResponse:
    batch_tag = uuid.uuid4().hex[:8]
    submissions = []
    for idx, item in enumerate(payload.answers, start=1):
        sub_id = f"{payload.student_id}-{item.question_id}-{batch_tag}-{idx}"
        submissions.append(
            {
                "submission_id": sub_id,
                "student_id": payload.student_id.strip(),
                "question_id": item.question_id.strip(),
                "answer": item.answer.strip(),
            }
        )

    status_code, gapi_resp = _call_gapi("POST", "/v1/submissions", {"submissions": submissions})
    record = {
        "timestamp": int(time.time()),
        "student_id": payload.student_id.strip(),
        "student_name": payload.student_name.strip(),
        "submission_ids": [s["submission_id"] for s in submissions],
        "question_map": {s["submission_id"]: s["question_id"] for s in submissions},
        "gapi_status": status_code,
        "gapi_response": gapi_resp,
    }
    _RECENT_SUBMISSIONS.appendleft(record)

    return JSONResponse(
        {
            "ok": 200 <= status_code < 300,
            "gapi_status": status_code,
            "submission_ids": record["submission_ids"],
            "question_map": record["question_map"],
            "gapi_response": gapi_resp,
        },
        status_code=status_code if status_code in (200, 202, 400, 401, 403, 413, 429, 502, 503) else 500,
    )


@app.post("/api/results")
def lookup_results(payload: ResultsLookupRequest) -> JSONResponse:
    status_code, gapi_resp = _call_gapi(
        "POST",
        "/v1/grades/lookup",
        {"submission_ids": payload.submission_ids},
    )
    return JSONResponse(
        {
            "ok": 200 <= status_code < 300,
            "gapi_status": status_code,
            "data": gapi_resp,
        },
        status_code=status_code if status_code in (200, 400, 401, 403, 502, 503) else 500,
    )


@app.post("/webhooks/gapi")
async def receive_webhook(request: Request) -> JSONResponse:
    raw = await request.body()
    if not _verify_webhook_signature(request, raw):
        raise HTTPException(status_code=401, detail="invalid webhook signature")
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        data = {"raw": raw.decode("utf-8", errors="replace")}

    event_entry = {
        "received_at": int(time.time()),
        "event": data.get("event", "unknown") if isinstance(data, dict) else "unknown",
        "payload": data,
    }
    _WEBHOOK_EVENTS.appendleft(event_entry)
    return JSONResponse({"ok": True, "received": event_entry["event"]})


@app.post("/api/simulate")
def simulate_students(payload: SimulateRequest) -> JSONResponse:
    """Bulk-submit simulated students to GAPISP in HMAC-signed batches."""
    t0 = time.perf_counter()
    batch_tag = uuid.uuid4().hex[:8]
    all_subs: list[dict[str, Any]] = []
    student_records: list[dict[str, Any]] = []
    for stu in payload.students:
        sid = stu.student_id.strip()
        sub_ids: list[str] = []
        q_map: dict[str, str] = {}
        for idx, item in enumerate(stu.answers, start=1):
            sub_id = f"{sid}-{item.question_id}-{batch_tag}-{idx}"
            sub_ids.append(sub_id)
            q_map[sub_id] = item.question_id.strip()
            all_subs.append({
                "submission_id": sub_id,
                "student_id": sid,
                "question_id": item.question_id.strip(),
                "answer": item.answer.strip(),
            })
        student_records.append({
            "timestamp": int(time.time()),
            "student_id": sid,
            "student_name": stu.student_name.strip(),
            "submission_ids": sub_ids,
            "question_map": q_map,
        })

    chunks_sent = 0
    chunks_ok = 0
    accepted_answers = 0
    errors: list[dict[str, Any]] = []
    chunk_size = payload.chunk_size
    for start in range(0, len(all_subs), chunk_size):
        chunk = all_subs[start:start + chunk_size]
        chunks_sent += 1
        status_code, resp = _call_gapi("POST", "/v1/submissions", {"submissions": chunk})
        if 200 <= status_code < 300:
            chunks_ok += 1
            accepted_answers += len(chunk)
        else:
            errors.append({"chunk": chunks_sent, "status": status_code, "detail": resp})

    # Record students into _RECENT_SUBMISSIONS (cap at deque maxlen).
    final_status = 200 if not errors else (207 if chunks_ok > 0 else 502)
    for rec in student_records:
        rec["gapi_status"] = 200 if not errors else final_status
        rec["gapi_response"] = {"batch_tag": batch_tag, "chunks_ok": chunks_ok, "chunks_sent": chunks_sent}
        _RECENT_SUBMISSIONS.appendleft(rec)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    sample_ids = [s["submission_id"] for s in all_subs[:20]]
    return JSONResponse(
        {
            "ok": len(errors) == 0,
            "batch_tag": batch_tag,
            "students_submitted": len(payload.students),
            "answers_total": len(all_subs),
            "answers_accepted": accepted_answers,
            "chunks_sent": chunks_sent,
            "chunks_ok": chunks_ok,
            "elapsed_ms": elapsed_ms,
            "sample_submission_ids": sample_ids,
            "errors": errors[:10],
        },
        status_code=final_status,
    )


@app.get("/api/summary")
def simulation_summary() -> dict[str, Any]:
    total_students = len(_RECENT_SUBMISSIONS)
    total_answers = sum(len(r.get("submission_ids", [])) for r in _RECENT_SUBMISSIONS)
    webhooks = list(_WEBHOOK_EVENTS)
    completed_students: set[str] = set()
    scores: list[float] = []
    for ev in webhooks:
        pl = ev.get("payload") or {}
        if isinstance(pl, dict):
            if pl.get("student_id"):
                completed_students.add(str(pl["student_id"]))
            total = pl.get("total_score")
            if isinstance(total, (int, float)):
                scores.append(float(total))
    return {
        "students_submitted": total_students,
        "answers_submitted": total_answers,
        "webhooks_received": len(webhooks),
        "unique_students_completed": len(completed_students),
        "avg_score": round(sum(scores) / len(scores), 4) if scores else None,
        "min_score": round(min(scores), 4) if scores else None,
        "max_score": round(max(scores), 4) if scores else None,
    }


@app.post("/api/clear")
def clear_site_logs() -> dict[str, Any]:
    _RECENT_SUBMISSIONS.clear()
    _WEBHOOK_EVENTS.clear()
    return {"cleared": True}


@app.get("/api/webhooks")
def list_webhooks(limit: int = 200) -> dict[str, Any]:
    n = max(1, min(limit, 5000))
    items = list(_WEBHOOK_EVENTS)[:n]
    return {"events": items, "total": len(_WEBHOOK_EVENTS)}


@app.get("/api/submissions")
def list_submissions(limit: int = 200) -> dict[str, Any]:
    n = max(1, min(limit, 5000))
    items = list(_RECENT_SUBMISSIONS)[:n]
    return {"submissions": items, "total": len(_RECENT_SUBMISSIONS)}


@app.post("/mcp")
async def mcp_http_endpoint(request: Request) -> JSONResponse:
    """Remote HTTP MCP endpoint (JSON-RPC 2.0) for the teacher side site."""
    if SITE_MCP_TOKEN:
        auth = request.headers.get("authorization", "")
        token = request.headers.get("x-site-token", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        if not token or not hmac.compare_digest(token, SITE_MCP_TOKEN):
            raise HTTPException(status_code=401, detail="unauthorized")
    try:
        msg = await request.json()
    except Exception as exc:
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON"}}, status_code=400)

    import httpx
    from .mcp_server import handle_rpc_request

    async def _dispatch_async():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://site.local") as client:
            def _sync_stub(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
                raise RuntimeError("use direct handler")
            return _sync_stub

    # Dispatch in-process using direct route functions (fast, no event-loop deadlock).
    def _local_api_call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        parsed = urllib.parse.urlparse(path)
        qs = urllib.parse.parse_qs(parsed.query)
        p = parsed.path
        if method == "GET" and p == "/api/config":
            return get_config()
        if method == "POST" and p == "/api/submit":
            resp = submit_exam(ExamSubmitRequest.model_validate(body or {}))
            return json.loads(resp.body.decode("utf-8"))
        if method == "POST" and p == "/api/simulate":
            resp = simulate_students(SimulateRequest.model_validate(body or {}))
            return json.loads(resp.body.decode("utf-8"))
        if method == "POST" and p == "/api/results":
            resp = lookup_results(ResultsLookupRequest.model_validate(body or {}))
            return json.loads(resp.body.decode("utf-8"))
        if method == "GET" and p == "/api/submissions":
            lim = int(qs.get("limit", ["200"])[0])
            return list_submissions(limit=lim)
        if method == "GET" and p == "/api/webhooks":
            lim = int(qs.get("limit", ["200"])[0])
            return list_webhooks(limit=lim)
        if method == "GET" and p == "/api/summary":
            return simulation_summary()
        if method == "POST" and p == "/api/clear":
            return clear_site_logs()
        raise ValueError(f"Unsupported route: {method} {path}")

    resp_obj = handle_rpc_request(msg, api_call=_local_api_call)
    if resp_obj is None:
        return JSONResponse({}, status_code=202)
    return JSONResponse(resp_obj)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("example_teacher_site.app:app", host="127.0.0.1", port=SITE_PORT, reload=False)
