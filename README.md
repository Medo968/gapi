# GAPI — National Exam AI Grading System

Grades Arabic and English exam answers with an LLM that returns rubric item IDs
only; code computes the score and reason. Phase 1 offline grading core plus a
Phase 2 server layer: FastAPI ingest with HMAC tenant auth, SQLite/Postgres
stores, a concurrent LLM worker, WAL durability, a bulk-results cursor API, and
webhook notifications. No Redis, queue engine, Docker or UI.

## Setup

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -e ".[dev]"

## Tests

    .\.venv\Scripts\python.exe -m pytest -q          # offline; live deselected
    .\.venv\Scripts\python.exe -m pytest -q -m live  # spends credit, needs key

## Hard rules

- The LLM returns rubric item IDs only. Code computes score and reason text.
- No student names or IDs in any LLM payload. No keys in git.
- Synthetic data is plumbing evidence only, never accuracy evidence.
- Dependencies: pydantic, httpx, pytest, fastapi, uvicorn, psycopg. Nothing else.

## Status

Test suite (offline, no Postgres): 1305 passed, 13 skipped, 1 xfailed.
Phase 1 grading core (T0-T8, C1-C8, F1-F7, G1-G6) and Phase 2 server layer done.
Fix Pass 6 (H0-H11) complete. Fix Pass 7 (J0-J8) complete:
- J0: Postgres tests runnable (open_store dispatches correctly).
- J1: merge damage removed (double token accounting, stray enqueue_batch, duplicate
  Budget import), SubmissionStore.ping restored, stale hourly/pinned-together text.
- J2: GAPI_RUN_TOKEN_CAP wired (one Budget per worker process, exit 5 at cap).
- J3: tenant verify() via run_in_threadpool (no DB on the event loop), global pause
  blocks POST /v1/submissions + PUT/PATCH/DELETE only, reads stay up.
- J4: provider outage handling (ProviderUnavailable after breaker_fails consecutive
  failures, rows stay pending, exponential backoff, GAPI_BREAKER_FAILS/
  GAPI_OUTAGE_BACKOFF_MAX_S settings).
- J5: pause freshness (Pipeline pause_check raises Paused before each batch, worker
  re-reads paused_tenants per page, RunStats.paused, loop sleeps interval_s on pause).
- J6: pending query partial index (migration 7 idx_submissions_pending on both backends,
  old indexes kept), pending_question_ids + count_pending on all stores + protocol,
  idle-only unknown-question check via cheap COUNT.
- J7: webhook delivery via ThreadPoolExecutor (GAPI_WEBHOOK_CONCURRENCY, only HTTP in
  pool threads, store on calling thread, one in-flight per tenant, retry/dead unchanged).
- J8: docs/runbook/env finalization (this commit).
Default provider: Together (`together`), DeepSeek V4.1 Flash 1214 — pricing unverified
until a live smoke run confirms it (see LIVE_RUNBOOK.md). Provider limits (RPS/TPM/
concurrency/prompt caching) are unknown; GAPI_LLM_CONCURRENCY=4 is a placeholder.
No accuracy claim is possible yet: `evals/gold/` is seeded with a clearly
labeled **synthetic placeholder** gold set (`synthetic_chemistry_en.jsonl`,
`synthetic_chemistry_ar.jsonl`) for CI plumbing only. Real teacher-graded gold
data must replace it before launch. The evaluator (`python -m gapi.evals.gold`)
refuses to report a pass on synthetic data unless `--allow-synthetic` is passed.
See deploy/README.md for the two-server deployment and LIVE_RUNBOOK.md for live checks.
Still open: live smoke test (needs API key); pricing unverified until then; real teacher gold set.

## Tenancy (fix pass H4)

With `GAPI_TENANT_AUTH=true`, requests are HMAC-signed per tenant and submission
ids are namespaced as `<tenant_id>/<client_id>` at the API boundary only.
Existing rows are NOT rewritten (no production data exists yet); ids without a
prefix are treated as the `default` tenant. Tenant secrets are stored in the
database in plain text because HMAC needs the raw secret; whether to encrypt
them at rest is Medo's decision.

## Known limitations

- Items accepted into the WAL and then rejected by the store as `daily_limit`
  stay in the WAL. After a crash, `replay_into_store` does not know the limits
  and would insert them.
- Namespacing does not rewrite existing rows; ids without a prefix belong to
  tenant `default`.
- The effective per-tenant rate limit is per API process, so it is multiplied
  by the number of API processes; the load balancer limit is the global one.

## Running the Postgres tests

Any PostgreSQL 14+ works. Start a server, create an empty database, then point
`GAPI_TEST_PG_URL` at it and run the suite:

    createdb gapi_test
    # PowerShell: $env:GAPI_TEST_PG_URL = "postgresql://postgres@127.0.0.1:5432/gapi_test"
    # bash:       export GAPI_TEST_PG_URL=postgresql://postgres@127.0.0.1:5432/gapi_test
    pytest -q

Without `GAPI_TEST_PG_URL` the 12 Postgres tests are skipped and everything
else runs on SQLite / in-memory stores.

## Admin plane (GAPISP v2.0 Task 6A)

Admin routes are exposed under `/admin/*` (exam boxes, pause switches, queue
health, override monitoring/backfill, audit log, and provider health) and
require `X-Admin-Token: <token>` matching `GAPI_ADMIN_TOKEN`. If
`GAPI_ADMIN_TOKEN` is unset, all `/admin/*` endpoints return `503`. MFA/VPN is
enforced at the deployment layer (see `deploy/README.md`). Migration 11 adds
`system_state`, `admin_audit_log`, and `provider_health`.

## Teacher plane (GAPISP v2.0 Task 6B)

Teacher-plane routes live under `/v1/rollups`, `/v1/rollups/distribution`, and
`/v1/review-queue` (with `POST /v1/review-queue/{submission_id}/override`)
behind tenant HMAC auth.
Teacher-plane identity is tenant-scoped today (HMAC auth is per-tenant). Per-teacher authentication/identity is a follow-up; overrides are attributed to `teacher:{tenant_id}` in the audit log.
