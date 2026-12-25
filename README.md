# GAPI — National Exam AI Grading System

Grades Arabic and English exam answers with an LLM that returns rubric item IDs only; code computes the score and reason. Includes the offline grading core, FastAPI ingest with HMAC tenant auth, SQLite/Postgres stores (migrations 1–14), durable Postgres queue hardening, concurrent LLM worker, admin & teacher planes, student result links, per-exam daily token budgets, WAL durability, bulk-results cursor API, and webhook notifications. No Redis, RabbitMQ, Docker, or UI.

See [`GAPISP_MASTER_MAP.md`](GAPISP_MASTER_MAP.md) for the full module map and [`docs/DECISIONS.md`](docs/DECISIONS.md) for accepted design decisions.

## Setup

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -e ".[dev]"

## Testing

    .\.venv\Scripts\python.exe -m pytest -q          # offline; live deselected
    .\.venv\Scripts\python.exe -m pytest -q -m live  # spends credit, needs key

Offline tests run against SQLite and in-memory stores. To run the Postgres tests too, set `GAPI_TEST_PG_URL` to a PostgreSQL 14+ database (e.g. `postgresql://postgres@127.0.0.1:5432/gapi_test`) and run `pytest -q`; without it, those tests are skipped.

## Hard rules

- The LLM returns rubric item IDs only. Code computes score and reason text.
- No student names or IDs in any LLM payload. No keys in git.
- Synthetic data is plumbing evidence only, never accuracy evidence.
- Dependencies: pydantic, httpx, pytest, fastapi, uvicorn, psycopg. Nothing else.

## Directory layout

- `gapi/` — all Python runtime and domain modules (`api/` holds gateway, admin, and result-link routers; `evals/` holds gold evaluation & metrics)
- `config/exam_boxes/` — `ExamBoxConfig` JSON templates and `exam_box.schema.json`
- `deploy/` — systemd units, env examples, and deployment guide (`deploy/README.md`)
- `docs/` — `DECISIONS.md`, `README.md`, and `proofs/`
- `evals/` — evaluation scripts and `evals/gold/` (synthetic placeholders + README)
- `samples/` — sample fixtures
- `tests/` — unit and integration test suite

## Task status

| Task | Description | Status |
| --- | --- | --- |
| 1–2 | Grade lineage, polarity, deterministic scoring, gold placeholders | Complete |
| 3–4 | Exam Box config, hot-reloading loader, registration API (`/v1/exams`, `/v1/questions`) | Complete |
| 5, 7 | Cache scope isolation, provider registry & failover | Complete |
| 6A | Admin plane (`/admin/*`, `X-Admin-Token`, audit log, pause switches, Migration 11) | Complete |
| 6B | Teacher plane (`/v1/rollups`, `/v1/review-queue`, override endpoint) | Complete |
| 8 | Durable queue hardening (Option B: `SKIP LOCKED`, `queue_claims`, `dead_letter_submissions`, Migration 12) | Complete |
| 9 | Persistent overrides & chunked idempotent backfill | Complete |
| 10 | Prompt hardening (random `<ans_8hex>` tags, `PROMPT_VERSION="p2"`, batch shuffling, cal cap) | Complete |
| 11 | Student result links (Migration 13) & per-exam daily token budget + auto-pause (Migration 14) | Complete |
| 12 | Docs, repo-map reconciliation, `docs/DECISIONS.md`, `_PROVIDER_SLUG_RE` & `source_map` cleanup | Complete |

## Running the stack

- **Oracle Cloud / Docker Compose (recommended):** See [`deploy/ORACLE_CLOUD.md`](deploy/ORACLE_CLOUD.md), [`deploy/docker-compose.yml`](deploy/docker-compose.yml), and [`deploy/Caddyfile`](deploy/Caddyfile) (PostgreSQL 17, PgBouncer transaction pooling with `prepare_threshold=None`, multi-process Uvicorn workers via `GAPI_UVICORN_WORKERS`, and horizontal `--multi-worker` grading replicas).
- **Two-server systemd deployment:** See [`deploy/README.md`](deploy/README.md) for systemd units, Postgres connection sizing, and smoke tests.
- **Teacher site integration & demo app:** Hand [`TEACHER_SITE_INTEGRATION.md`](TEACHER_SITE_INTEGRATION.md) to any teacher's site engineering team, or run [`example_teacher_site/`](example_teacher_site/) locally.

## Recent additions

- **Providers:** Added `deepseek_direct` (`deepseek-flash`), `google_ai_studio`, and OpenRouter presets (`wafer`, `coreweave`, `relace`) with updated pricing in `gapi/pricing.py`.
- **Per-exam model overrides & Shadow Compare:** `PUT /admin/exams/{tenant_id}/{exam_id}/model`, `POST/GET /admin/exams/{tenant_id}/{exam_id}/shadow-compare` (`gapi/shadow.py`) to compare candidate models on graded essays without overwriting student grades.
- **Remote HTTP MCP (`POST /mcp`) & upgraded `gapi/mcp_server.py` (`v2.0.0`, 33 tools):** Connect Antigravity or Claude Code directly to your running server over HTTPS (`Authorization: Bearer <GAPI_ADMIN_TOKEN>`) or via local `stdio`.
- **Tenant & webhook admin management:** `GET/POST /admin/tenants`, `PUT /admin/tenants/{tenant_id}/webhook`, `POST /admin/tenants/{tenant_id}/pause`, and `POST /admin/tenants/{tenant_id}/rotate-secret`.
- **Scale & performance fixes:** Disabled `psycopg` prepared statements for PgBouncer transaction pooling (`prepare_threshold=None`), added migration 16 composite index `idx_submissions_tenant_student_q`, and replaced the N+1 exam results scan with a direct `JOIN` (`list_exam_grades`).

## Environment variables (quick reference)

Full list and operational notes live in [`deploy/README.md`](deploy/README.md) and `.env.example`:
- **Storage & queue**: `GAPI_STORE_PATH`, `GAPI_WAL_ROOT`, `GAPI_STORAGE_ROOT`, `GAPI_WORKER_FETCH` (default `500`), `GAPI_CLAIM_TTL_S` (default `600`), `GAPI_WORKER_ID`
- **Auth & secrets**: `GAPI_TENANT_AUTH`, `GAPI_ADMIN_TOKEN`, `GAPI_RESULT_LINK_SECRET`, `GAPI_REQUIRE_AUTH`, `GAPI_API_TOKEN`
- **Provider & failover**: `GAPI_PROVIDER`, `OPENROUTER_API_KEY`, `GAPI_PROVIDER_ONLY`, `GAPI_PROVIDER_FALLBACK`, `GAPI_MODEL`
- **Safety & limits**: `GAPI_PAUSE_FILE`, `GAPI_RUN_TOKEN_CAP`, `GAPI_BREAKER_FAILS`, `GAPI_OUTAGE_BACKOFF_MAX_S`, `GAPI_LLM_CONCURRENCY`

## Per-teacher identity

Tenant HMAC auth is per-tenant. All teacher-plane actions (rubric edits, overrides, review queue reads) are attributed to `teacher:{tenant_id}` in the audit log. Per-teacher authentication and per-teacher audit attribution is a follow-up. This is acceptable for now because a tenant is a teacher site — the tenant is the operating unit.

## Tenancy (fix pass H4)

With `GAPI_TENANT_AUTH=true`, requests are HMAC-signed per tenant and submission ids are namespaced as `<tenant_id>/<client_id>` at the API boundary only. Existing rows are not rewritten; ids without a prefix are treated as the `default` tenant. Tenant secrets are stored in the database in plain text because HMAC needs the raw secret.

## What's not done yet

- **Real teacher gold data**: `evals/gold/` contains synthetic placeholder files only (`synthetic_chemistry_en.jsonl`, `synthetic_chemistry_ar.jsonl`). Real teacher-graded data must replace them before claiming 97% accuracy or launching.
- **Live smoke test & pricing verification**: requires an API key (see [`LIVE_RUNBOOK.md`](LIVE_RUNBOOK.md)).
- **Per-teacher auth & audit attribution**: tenant-scoped today (`teacher:{tenant_id}`).
- **Redis hot cache / RabbitMQ queue**: deferred; Option B (hardened shared Postgres queue) is the accepted choice.
- **`GAPI_RESULT_LINK_SECRET` in production**: must be set to a strong random value (otherwise result-link routes return `503`).

## Known limitations

- Items accepted into the WAL and then rejected by the store as `daily_limit` stay in the WAL; after a crash, `replay_into_store` does not know the limits and would insert them.
- Namespacing does not rewrite existing rows; ids without a prefix belong to tenant `default`.
- The effective per-tenant rate limit is per API process, so it is multiplied by the number of API processes; the load balancer limit is the global one.
