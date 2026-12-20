# GAPI — Phase 1

Offline grading core for the National Exam AI Grading System.
No API server, queue, Redis, Postgres, Docker, UI or tenancy (those are phases 2–7).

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
- Dependencies: pydantic, httpx, pytest. Nothing else.

## Status

Phase 1 grading core: T0-T8, C1-C8, F1-F7, G1-G6 done.
Phase 2 server layer: P2-1..P2-24 done.
Test suite (offline): 1051 passed, 1 xfailed.
Default provider: ModelRun (`modelrun`), DeepSeek V4.1 Flash 1214 — pricing unverified until a live smoke run confirms it (see `LIVE_RUNBOOK.md`).
C9 (live smoke) blocked: no key in the repo, spending requires Medo.
No accuracy claim is possible: the repo ships no real teacher gold set.
Phase 2 complete: store (SQLite + Postgres), FastAPI ingest, hourly worker,
WAL durability (FileStorage + uploader), persistent cache, analytics CLI,
config/auth/observability, request-size limit, PgStore reconnect, systemd units.
See deploy/README.md for the two-server deployment and LIVE_RUNBOOK.md for Phase 1.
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
