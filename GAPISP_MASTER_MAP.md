# GAPISP Master Map (As Implemented)

This document is the source of truth for the repository as implemented across Tasks 1–12.
It reflects the real `gapi/` package layout rather than the original aspirational v2.0 directory names (`core/`, `services/`, `dashboards/`).

## Shipped vs. Deferred Overview

| Area | Status | Notes |
| --- | --- | --- |
| Grading core (`normalize`, `scoring`, `parser`, `router`, `hashing`, `prompts`) | Shipped | Offline deterministic scoring; LLM returns item IDs only |
| Exam Box config & registration (Tasks 3–4) | Shipped | `ExamBoxConfig`, hot-reloading loader, `/v1/exams`, `/v1/questions`, `/v1/questions/{id}/calibration` |
| Cache scoping & failover (Tasks 5, 7) | Shipped | Scoped hash keys (`tenant_id` / `"GLOBAL"`); primary + fallback provider routing |
| Admin plane (Task 6A) | Shipped | `/admin/*` with `X-Admin-Token`, persistent global/exam pause, audit log, queue & provider health |
| Teacher plane (Task 6B) | Shipped | `/v1/rollups`, `/v1/rollups/distribution`, `/v1/review-queue`, override endpoint |
| Durable queue hardening (Task 8) | Shipped (Option B) | Postgres `FOR UPDATE SKIP LOCKED`, `queue_claims`, `dead_letter_submissions` |
| Overrides & idempotent backfill (Task 9) | Shipped | `overrides` table, chunked idempotent backfill (`backfill_cursor` column deferred) |
| Prompt hardening (Task 10) | Shipped | Per-batch random `<ans_8hex>` tags, `PROMPT_VERSION="p2"`, batch shuffling, uncached cal cap |
| Student result links & daily token budget (Task 11) | Shipped | HMAC-bound hashed tokens (`student_result_tokens`), `exam_token_usage`, auto-pause on budget hit |
| Repo map, decisions log & cleanup (Task 12) | Shipped | This doc, `docs/DECISIONS.md`, `_PROVIDER_SLUG_RE` removed, `source_map` `"default"` tag |
| Real teacher-graded gold set | Deferred | `evals/gold/` contains synthetic placeholders only; required before claiming 97% accuracy |
| Per-teacher authentication & audit identity | Deferred | Tenant HMAC only today; teacher actions logged as `teacher:{tenant_id}` |
| Redis hot cache / RabbitMQ queue | Deferred | Accepted Option B uses shared managed Postgres instead |
| Backfill `backfill_cursor` column | Deferred | Optional; idempotent re-process is cheap at current scale |

## Non-Negotiable Rules

1. **LLM returns rubric item IDs only**: code computes scores and reason text (`gapi/scoring.py`).
2. **No student names or IDs in any LLM payload**: only normalized answer text enters `gapi/prompts.py`.
3. **Durable acknowledge before HTTP 202**: `POST /v1/submissions` commits to the store (and fsyncs the node-local WAL) before returning `202`.
4. **Full audit lineage**: grades record `rubric_version`, `provider`, `model`, `prompt_version`, and `tier`; mutations record entries in `admin_audit_log`; `ExamBoxConfig` resolutions record per-field provenance in `source_map`.
5. **Synthetic data is plumbing evidence only**: never used to claim grading accuracy.
6. **No keys in git**: secrets live in environment variables / `/etc/gapi/*.env`.

## Directory Layout (As Implemented)

```text
.
├── gapi/                   # Main Python package (all runtime & domain modules)
│   ├── api/                # FastAPI routers: gateway (__init__.py), admin.py, result_links.py
│   └── evals/              # Gold set evaluator (gold.py) and metrics (metrics.py)
├── config/exam_boxes/      # ExamBoxConfig JSON templates and exam_box.schema.json
├── deploy/                 # Two-server systemd units, env examples, and deploy/README.md
├── docs/                   # DECISIONS.md, README.md, and proofs/
├── evals/                  # Evaluation scripts and evals/gold/ (synthetic placeholders + README)
├── samples/                # Sample payloads / fixtures
├── tests/                  # Offline unit & integration test suite (live tests marked `live`)
├── GAPISP_MASTER_MAP.md    # This file
├── LIVE_RUNBOOK.md         # Live smoke test & pricing verification guide
└── README.md               # Quickstart, status, tenancy, and layout overview
```

## Module Map (`gapi/`)

- **Schema & config**: `schema.py` (Pydantic models), `config.py` (`Settings.from_env`), `exam_box.py` (`ExamBoxConfig`, `resolve_exam_box_config`, `ExamBoxConfigLoader`), `registration.py` (DB registration for exam boxes & questions).
- **Grading core**: `normalize.py` (Unicode/Arabic normalization, `unify_taa_marbuta_in_hash`, `subject_mode`), `hashing.py` (cache keys & config version hashing), `prompts.py` (`PROMPT_VERSION="p2"`, randomized `<ans_8hex>` tags, calibration cap), `parser.py` (strict reply line parser), `scoring.py` (deterministic score & reason builder), `router.py` (injection, forged-reply, pass-mark, and length routing), `rubric.py` (rubric helpers).
- **LLM & resilience**: `llm.py` (`MockClient`, `OllamaClient`, `OpenRouterClient`, `build_client`), `llm_gate.py` (concurrency/RPS/TPM gate), `budget.py` (`Budget`, `BudgetExceeded`, `ExamBudgetExceeded`), `pricing.py` (provisional pricing table).
- **Pipeline & worker**: `pipeline.py` (dedup, batch shuffling, retry, bisect, breaker, usage hook, cache buffering), `worker.py` (`run_once`, loop, claims, dead-lettering, pause checks, outage backoff, token budget auto-pause).
- **Persistence & durability**: `store.py` (protocol, `InMemorySubmissionStore`, `SqliteStore`, SQLite migrations 1–14), `pg_store.py` (`PgStore`, Postgres migrations 1–14, `FOR UPDATE SKIP LOCKED`, advisory lock), `cache.py` / `cache_store.py` (grade cache stores), `wal.py` / `wal_uploader.py` (node-local fsynced WAL), `storage.py` (storage helpers).
- **Auth, tenancy & links**: `auth.py`, `tenants.py`, `tenant_auth.py` (HMAC tenant auth), `ratelimit.py`, `netguard.py`, `result_links.py` (HMAC-bound hashed expiring student result links).
- **API & operations**: `api/__init__.py` (gateway, `/v1/*` tenant & teacher routes), `api/admin.py` (`/admin/*` routes), `api/result_links.py` (student result-link mint & fetch), `admin.py` (admin CLI/helpers), `overrides.py` (`apply_override`, idempotent `backfill_override`), `analytics.py`, `webhooks.py`, `observability.py` (`/metrics`), `cli.py`.

## Task Status (1–12)

| Task | Scope | Status |
| --- | --- | --- |
| 1 | Grade lineage fields, rubric/calibration foundation, `evals/gold/` synthetic placeholders | Complete |
| 2 | Polarity (`add`/`deduct`/`mixed`) & deterministic scoring updates | Complete |
| 3 | Exam Box config (`ExamBoxConfig`, templates, schema, `ExamBoxConfigLoader`) | Complete |
| 4 | Registration API (`/v1/exams`, `/v1/questions`, `/v1/questions/{id}/calibration`) | Complete |
| 5 | Cache scope isolation (`tenant_isolated` vs `global_exam`) | Complete |
| 6A | Admin plane (`/admin/*`, `X-Admin-Token`, audit log, pause switches, queue & provider health, Migration 11) | Complete |
| 6B | Teacher plane (`/v1/rollups`, `/v1/rollups/distribution`, `/v1/review-queue`, override endpoint) | Complete |
| 7 | Provider registry & failover routing (`build_client`, primary/fallback pin) | Complete |
| 8 | Durable queue hardening (Option B: `FOR UPDATE SKIP LOCKED`, `queue_claims`, `dead_letter_submissions`, Migration 12) | Complete |
| 9 | Persistent overrides & chunked idempotent backfill | Complete |
| 10 | Prompt hardening (random `<ans_8hex>` tags, `PROMPT_VERSION="p2"`, batch shuffling, cal cap, injection & collision tests) | Complete |
| 11 | Student result links (Migration 13) & per-exam daily token budget with auto-pause (Migration 14) | Complete |
| 12 | Docs, repo-map reconciliation, `docs/DECISIONS.md`, `_PROVIDER_SLUG_RE` removal, `source_map` `"default"` tag | Complete |

## Accepted Design Decisions

See [`docs/DECISIONS.md`](docs/DECISIONS.md) for the full append-only rationale:
- **Queue (Option B)**: Shared managed Postgres with `SKIP LOCKED`, `queue_claims`, and `dead_letter_submissions`. Redis deferred.
- **Per-teacher identity**: Tenant HMAC auth only; teacher actions attributed to `teacher:{tenant_id}`.
- **Backfill cursor**: Idempotent re-process; `backfill_cursor` column deferred until scale requires it.
- **Prompt delimiters & `PROMPT_VERSION`**: Per-batch random XML-style tag `ans_<8hex>`; history: `p1` (static `⟦`/`⟧`) → `p2` (random XML tags, Task 10). Old `p1` cache entries are unreachable by design.
- **Result link secret**: `GAPI_RESULT_LINK_SECRET` required for minting and verifying student result links.
- **`source_map` default layer**: Unset fields are tagged `"default"`, not `"global"`.

## Open Deferred Items

- Replace synthetic placeholders in `evals/gold/` with real teacher-graded data before claiming 97% accuracy.
- Live provider smoke test and pricing verification (see `LIVE_RUNBOOK.md`).
- Per-teacher authentication and per-teacher audit attribution.
- Optional `backfill_cursor TEXT` column on `overrides` if override backfills grow into multi-million-row runs.
- Redis hot cache / RabbitMQ queue (deferred unless Postgres queue hits scaling limits).

## Gold Set Status

`evals/gold/` currently holds **synthetic placeholder** files (`synthetic_chemistry_en.jsonl`, `synthetic_chemistry_ar.jsonl`) for CI plumbing only. Real teacher-graded data must replace them before launch or before making any 97% accuracy claim. The evaluator (`python -m gapi.evals.gold`) refuses to pass synthetic data unless `--allow-synthetic` is explicitly passed.
