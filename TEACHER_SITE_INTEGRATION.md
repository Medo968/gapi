# GAPISP Integration Guide — Teacher Site Engineering Team

This guide explains everything your backend team needs to connect your exam website to **GAPISP** (AI exam grading platform): authentication, exam/question setup, submitting student answers, fetching grades, and receiving verified completion webhooks.

> **Security Rule (Important):** Never put `GAPI_KEY_ID` or `GAPI_SECRET` in frontend JavaScript, mobile apps, or browser requests. All calls to GAPISP **must** be signed and sent from your backend server.

---

## 1. Credentials & Base Info

The GAPISP admin will provide you with:

| Variable | Description |
| :--- | :--- |
| `GAPI_BASE_URL` | Base URL of the GAPISP API (e.g., `<GAPI_BASE_URL>` with no trailing slash). |
| `GAPI_KEY_ID` | Your tenant's API key identifier (sent in `X-GAPI-Key`). |
| `GAPI_SECRET` | Your tenant's shared HMAC-SHA256 secret (never transmitted on the wire). |

You will provide the GAPISP admin with:

| Variable | Description |
| :--- | :--- |
| Webhook URL | A public **HTTPS** endpoint on your backend (e.g., `<YOUR_SITE_BASE_URL>/webhooks/gapi`) to receive `student_exam_completed` events. Private/loopback IPs are blocked by SSRF protection. |

---

## 2. Authentication (HMAC-SHA256 Request Signing)

Every `/v1/*` request must include these three headers:

| Header | Value |
| :--- | :--- |
| `X-GAPI-Key` | Your `GAPI_KEY_ID`. |
| `X-GAPI-Timestamp` | Current Unix timestamp in **integer seconds** (UTC). Allowed clock skew: **±300 seconds (5 minutes)**. |
| `X-GAPI-Signature` | Lowercase hex **HMAC-SHA256** digest of the canonical string below, signed with `GAPI_SECRET`. |

### Canonical String Format

Join these 5 fields with a single newline (`\n`):

```text
{timestamp}\n{METHOD}\n{path}\n{query}\n{sha256_hex(raw_body)}
```

- `METHOD`: Uppercase HTTP method (`POST`, `GET`, `PATCH`).
- `path`: URL path **only** (e.g., `/v1/submissions`, no host, no query string).
- `query`: Raw query string without leading `?` (empty string `""` if none).
- `raw_body`: Exact raw UTF-8 request body bytes (empty bytes `b""` for `GET`).

### Signing Helper — Python

```python
import hashlib
import hmac
import time


def sign_gapi_request(
    secret: str,
    key_id: str,
    method: str,
    path: str,
    query: str,
    raw_body: bytes,
) -> dict[str, str]:
    ts = str(int(time.time()))
    body_hash = hashlib.sha256(raw_body).hexdigest()
    canonical = f"{ts}\n{method.upper()}\n{path}\n{query}\n{body_hash}".encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return {
        "Content-Type": "application/json; charset=utf-8",
        "X-GAPI-Key": key_id,
        "X-GAPI-Timestamp": ts,
        "X-GAPI-Signature": sig,
    }
```

### Signing Helper — Node.js

```javascript
const crypto = require("crypto");

function signGapiRequest({ secret, keyId, method, path, query = "", rawBody = "" }) {
  const ts = Math.floor(Date.now() / 1000).toString();
  const bodyBuf = Buffer.isBuffer(rawBody) ? rawBody : Buffer.from(rawBody, "utf8");
  const bodyHash = crypto.createHash("sha256").update(bodyBuf).digest("hex");
  const canonical = `${ts}\n${method.toUpperCase()}\n${path}\n${query}\n${bodyHash}`;
  const sig = crypto.createHmac("sha256", secret).update(canonical, "utf8").digest("hex");
  return {
    "Content-Type": "application/json; charset=utf-8",
    "X-GAPI-Key": keyId,
    "X-GAPI-Timestamp": ts,
    "X-GAPI-Signature": sig,
  };
}
```

> **Tip:** Always sign the **exact serialized bytes** you send in the HTTP body (do not re-serialize JSON after signing, or whitespace/key-order differences will cause `401 unauthorized`).

---

## 3. Recommended Integration Flow

1. **Before the exam:** Register your exam box (`POST /v1/exams`) and questions (`POST /v1/questions`) — or confirm the exact `exam_id` and `question_id` values created for you in the GAPISP Admin Dashboard.
2. **When a student submits:** Forward all answers in a batch to `POST /v1/submissions` (returns `202 Accepted` immediately; grading runs asynchronously on GAPISP workers).
3. **Receiving results (choose one or combine both):**
   - **Recommended (push):** Listen for `student_exam_completed` at your HTTPS webhook endpoint.
   - **Polling (fallback / live UI):** Call `POST /v1/grades/lookup` with the student's `submission_ids` or `GET /v1/exams/{exam_id}/students/{student_id}/grades`.

---

## 4. API Reference

### 4.1 Exam & Question Management

| Method & Path | Purpose |
| :--- | :--- |
| `POST /v1/exams` | Create/register an exam box. |
| `GET /v1/exams` | List all exam boxes for your tenant. |
| `GET /v1/exams/{exam_id}` | Get one exam box. |
| `PATCH /v1/exams/{exam_id}` | Update exam box settings (e.g., pause/resume). |
| `POST /v1/questions` | Register a question rubric under an `exam_id`. |

*(Per-exam AI provider/model selection is managed exclusively by the GAPISP admin and cannot be overridden by tenant requests.)*

---

### 4.2 Submit Student Answers (`POST /v1/submissions`)

Accepts a batch of one or more student answers and returns **`202 Accepted`** immediately.

**Request Body:**

```json
{
  "submissions": [
    {
      "submission_id": "stu_1001-q1_mcq-a1b2c3d4-1",
      "student_id": "stu_1001",
      "question_id": "q1_mcq",
      "answer": "مفرد"
    },
    {
      "submission_id": "stu_1001-q2_bool-a1b2c3d4-2",
      "student_id": "stu_1001",
      "question_id": "q2_bool",
      "answer": "صح"
    },
    {
      "submission_id": "stu_1001-q3_essay-a1b2c3d4-3",
      "student_id": "stu_1001",
      "question_id": "q3_essay",
      "answer": "الطالبُ: فاعل مرفوع وعلامة رفعه الضمة الظاهرة لأنه مفرد."
    }
  ]
}
```

**Field Constraints:**
- `submission_id`: Unique per tenant. Re-sending the exact same `(submission_id, student_id, question_id, answer)` is safely deduplicated (`duplicates`). Re-using a `submission_id` with different content lands in `conflicts`.
- `student_id`: Your stable student identifier (used to group full exam results and trigger `student_exam_completed`).
- `question_id`: Must match a registered question if question validation is enabled.
- `answer`: Max length defaults to `8000` characters (`answer_too_long` if exceeded).

**Response (`202 Accepted`):**

```json
{
  "accepted": [
    "stu_1001-q1_mcq-a1b2c3d4-1",
    "stu_1001-q2_bool-a1b2c3d4-2",
    "stu_1001-q3_essay-a1b2c3d4-3"
  ],
  "duplicates": [],
  "conflicts": [],
  "rejected": []
}
```

Possible `rejected[].reason` values: `answer_too_long`, `unknown_question`, `exam_paused`, `daily_limit`.

**Notable Status Codes:**

| Code | Meaning & Recommended Action |
| :--- | :--- |
| `202` | Batch processed (still inspect `rejected` and `conflicts`). |
| `401` | Invalid signature, unknown `X-GAPI-Key`, or timestamp skew > 300s. |
| `403` | Tenant is paused. |
| `413` | Batch size exceeds tenant burst limit — split into smaller batches. |
| `429` | Rate limit or daily limit hit — wait `Retry-After` seconds before retrying. |
| `503` | Global pause or temporary store unavailability — retry with exponential backoff. |

---

### 4.3 Check Submission Status (`GET /v1/submissions/{submission_id}`)

```json
{
  "submission_id": "stu_1001-q1_mcq-a1b2c3d4-1",
  "status": "graded"
}
```

---

### 4.4 Bulk Grade Lookup (`POST /v1/grades/lookup`)

Fetch grades for up to **1,000** `submission_ids` in a single request.

**Request Body:**

```json
{
  "submission_ids": [
    "stu_1001-q1_mcq-a1b2c3d4-1",
    "stu_1001-q2_bool-a1b2c3d4-2",
    "stu_1001-q3_essay-a1b2c3d4-3"
  ]
}
```

**Response (`200 OK`):**

```json
{
  "grades": [
    {
      "submission_id": "stu_1001-q1_mcq-a1b2c3d4-1",
      "item_ids": ["r1"],
      "score": 2.0,
      "max_score": 2.0,
      "reason": "exact match",
      "tier": "deterministic",
      "status": "graded",
      "flags": [],
      "model": null,
      "provider": null,
      "prompt_version": "v1",
      "rubric_version": "v1"
    }
  ],
  "pending": ["stu_1001-q3_essay-a1b2c3d4-3"],
  "unknown": []
}
```

- `grades`: Completed grade records (check `status == "review"` to flag answers needing teacher review).
- `pending`: Accepted and queued/grading; poll again in a few seconds.
- `unknown`: `submission_id` not found for your tenant.

---

### 4.5 Other Grade Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /v1/grades/{submission_id}` | Fetch one grade (`404` if not yet graded). |
| `GET /v1/grades?cursor=&limit=1000` | Incremental keyset-paginated sync (`limit`: `1..5000`). Store `next` as your cursor for the next pull. |
| `GET /v1/exams/{exam_id}/results` | Full exam results grouped by `student_id` (`total_score`, `max_score`, `percent`, `status`, `answers`). |
| `GET /v1/exams/{exam_id}/students/{student_id}/grades` | Full graded answers for one student in one exam. |

---

## 5. Webhooks (`student_exam_completed`)

When **all** questions registered for an `exam_id` have been graded for a given `student_id`, GAPISP sends a single `POST` request to your registered HTTPS webhook URL.

### Webhook Headers

GAPISP signs outbound webhooks using the **exact same HMAC-SHA256 format** as inbound API requests, signed with your `GAPI_SECRET`:

```text
Content-Type: application/json
X-Gapi-Key: <your key_id>
X-Gapi-Timestamp: <unix seconds>
X-Gapi-Signature: <hex HMAC-SHA256 of "{ts}\nPOST\n{webhook_path}\n{webhook_query}\n{sha256(raw_body)}">
```

*(Note: HTTP header lookup should always be case-insensitive.)*

### Webhook Payload Example

```json
{
  "event": "student_exam_completed",
  "tenant_id": "demo",
  "exam_id": "arabic-demo-exam-1",
  "student_id": "stu_1001",
  "total_score": 6.5,
  "max_score": 7.0,
  "percent": 92.86,
  "status": "complete",
  "graded_count": 3,
  "question_count": 3,
  "review_count": 0,
  "answers": [
    {
      "submission_id": "stu_1001-q1_mcq-a1b2c3d4-1",
      "question_id": "q1_mcq",
      "score": 2.0,
      "max_score": 2.0,
      "reason": "exact match",
      "status": "graded",
      "graded_at": "2026-12-25T21:15:00+00:00"
    }
  ],
  "at": "2026-12-25T21:15:00+00:00"
}
```

- `status` is `"complete"` when all answers are finalized, or `"review"` if at least one answer requires teacher review (`review_count > 0`).
- `student_exam_completed` is emitted **once** per `(tenant_id, exam_id, student_id)`.

### Webhook Receiver Verification — Python

```python
import hashlib
import hmac


def verify_gapi_webhook(
    secret: str,
    method: str,
    path: str,
    query: str,
    timestamp: str,
    signature: str,
    raw_body: bytes,
) -> bool:
    if not timestamp or not signature:
        return False
    body_hash = hashlib.sha256(raw_body).hexdigest()
    canonical = f"{timestamp}\n{method.upper()}\n{path}\n{query}\n{body_hash}".encode("utf-8")
    expected = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)
```

### Best Practices for Your Webhook Endpoint

1. Verify `X-Gapi-Signature` against the **raw request body bytes** before parsing JSON.
2. Return **`200 OK`** quickly (within a few seconds; GAPISP times out after **10 seconds**).
3. Persist the event / enqueue internal processing asynchronously rather than doing heavy work inline.
4. Make your handler idempotent (keyed by `(exam_id, student_id)`).

---

## 6. Go-Live Checklist for Your Team

- [ ] Server clock synchronized via **NTP** (keeps `X-GAPI-Timestamp` within ±300s).
- [ ] `GAPI_KEY_ID` and `GAPI_SECRET` stored securely in backend env/secrets manager (never in frontend code).
- [ ] Unique, deterministic `submission_id` format so retries never create duplicate charges or grades.
- [ ] Retry logic with backoff for `429` (respecting `Retry-After`) and `503` responses.
- [ ] Public **HTTPS** webhook endpoint live, verifying `X-Gapi-Signature`, and returning `2xx` within 10s.
- [ ] UI displays `"review"` status clearly when a grade or completed exam requires teacher confirmation.
- [ ] Batch large exam imports instead of sending 1 answer per HTTP request during peak traffic.

---

## 7. Working Reference Implementation

A minimal runnable demo showing the complete flow (Arabic exam UI, backend HMAC-SHA256 signing, `POST /v1/submissions`, `POST /v1/grades/lookup` polling, and `POST /webhooks/gapi` signature verification) is included in this repository under `example_teacher_site/`:

- `example_teacher_site/app.py` — Backend proxy & webhook receiver.
- `example_teacher_site/index.html` — Sample RTL Arabic exam UI + Teacher Webhook viewer.
- `example_teacher_site/README.md` — Local run instructions.
