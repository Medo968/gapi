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

Test suite (offline, no Postgres): 1299 passed, 12 skipped, 1 xfailed.
Phase 1 grading core (T0-T8, C1-C8, F1-F7, G1-G6) and Phase 2 server layer done.
Fix Pass 6 (H0-H11) complete:
- H6b: per-thread Postgres connections for the API (the worker keeps one).
- H7: concurrent LLM dispatch (ThreadPoolExecutor) + a shared LLMGate rate gate.
- H8: keyset-paginated worker, batched grade/cache writes, transient retries with
  attempts_exhausted, pause file, single-worker advisory lock (exit 6), 30s idle
  loop, long-running systemd service (the hourly oneshot timer was removed).
- H9: bulk results GET /v1/grades (cursor) + POST /v1/grades/lookup, tenant-scoped.
- H10: webhook notifications (netguard SSRF guard, outbox, signed delivery, retry/dead).
- H11: evals/loadtest.py synthetic load test (plumbing only, not capacity).
Default provider: ModelRun (`modelrun`), DeepSeek V4.1 Flash 1214 — pricing unverified
until a live smoke run confirms it (see LIVE_RUNBOOK.md). Provider limits (RPS/TPM/
concurrency/prompt caching) are unknown; GAPI_LLM_CONCURRENCY=4 is a placeholder.
No accuracy claim is possible: the repo ships no real teacher gold set.
See deploy/README.md for the two-server deployment and LIVE_RUNBOOK.md for live checks.
Still open: live smoke test (needs API key); pricing unverified until then.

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
