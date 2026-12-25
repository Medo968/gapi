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
_WEBHOOK_EVENTS: deque[dict[str, Any]] = deque(maxlen=200)
_RECENT_SUBMISSIONS: deque[dict[str, Any]] = deque(maxlen=200)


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


@app.get("/api/webhooks")
def list_webhooks() -> dict[str, Any]:
    return {"events": list(_WEBHOOK_EVENTS)}


@app.get("/api/submissions")
def list_submissions() -> dict[str, Any]:
    return {"submissions": list(_RECENT_SUBMISSIONS)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("example_teacher_site.app:app", host="127.0.0.1", port=SITE_PORT, reload=False)
