# Example Teacher Exam Site (Side Demo App)

A minimal standalone teacher exam site in `D:\GAPISP\example_teacher_site\` that connects to your running `GAPISP` server using **HMAC-SHA256 tenant signing** (`X-GAPI-Key`, `X-GAPI-Timestamp`, `X-GAPI-Signature`).

It lets you:
- Take a sample Arabic exam (MCQ, True/False, Essay/إعراب) and submit answers via `POST /v1/submissions`.
- Poll live student grades via `POST /v1/grades/lookup`.
- Receive and inspect `student_exam_completed` / `grades.available` webhooks at `POST /webhooks/gapi`.

## Quick Start (PowerShell)

1. **Terminal 1 — Keep GAPISP API running** (in `D:\GAPISP`):
   ```powershell
   .\.venv\Scripts\python.exe -m gapi.api --log-level INFO
   ```
   *(Make sure your tenant exists and you have its `key_id` and `secret` from `/admin/dashboard`.)*

2. **Terminal 2 — Start the Example Teacher Site** (in `D:\GAPISP`):
   ```powershell
   cd D:\GAPISP
   $env:GAPI_KEY_ID = "YOUR_TENANT_KEY_ID"
   $env:GAPI_SECRET = "YOUR_TENANT_SECRET"
   $env:EXAM_ID     = "arabic-demo-exam-1"
   # Optional: verify incoming webhooks
   # $env:GAPI_WEBHOOK_SECRET = "YOUR_WEBHOOK_SECRET"

   .\.venv\Scripts\python.exe -m uvicorn example_teacher_site.app:app --host 127.0.0.1 --port 8080
   ```
   *(By default `GAPI_BASE_URL` targets port `8000` on loopback; override it if your GAPISP server runs elsewhere.)*

3. **Open the site:**
   - Student Exam UI & Teacher Webhook tab: loopback port `8080`, path `/`
   - Webhook callback path to register in GAPISP tenant settings: loopback port `8080`, path `/webhooks/gapi`

## Mapping Question IDs

If your exam in GAPISP uses different `question_id` values than the default `q1_mcq`, `q2_bool`, `q3_essay`, expand **"إعدادات ربط معرّفات الأسئلة بـ GAPISP"** at the top of the exam page and enter your real IDs.

## Running in Legacy Mode (no tenant auth)

If your GAPISP server is running with tenant auth OFF (legacy mode), simply leave `GAPI_KEY_ID` and `GAPI_SECRET` unset and start `uvicorn` directly—the site will still forward submissions and poll results.
