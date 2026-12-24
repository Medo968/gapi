# Accepted Design Decisions

Short, append-only log of accepted deviations from the original GAPISP v2.0 spec.

## Queue (Task 8)

**Decision:** Option B — harden the Postgres `pending` table into a durable queue (`SELECT ... FOR UPDATE SKIP LOCKED`, `queue_claims` visibility timeout table, `dead_letter_submissions` table, retry counters). Redis/RabbitMQ hot cache and queue are deferred.

**Rationale:** Managed Postgres already satisfies the durable-acknowledge-before-202 rule without introducing new operational dependencies or dual-write failure modes. In multi-node deployments, all ingest nodes and workers must share the same Postgres `GAPI_STORE_PATH`.

## Per-teacher identity (Tasks 6A/6B)

**Decision:** Tenant HMAC auth is per-tenant only. All teacher-plane actions (rubric edits, overrides, review queue reads) are attributed to `teacher:{tenant_id}` in the audit log.

**Rationale:** Today a tenant represents a teacher site and is the operating unit. Per-teacher authentication and per-teacher audit attribution remain a follow-up.

## Backfill cursor (Task 9)

**Decision:** Backfill is idempotent—each run re-processes all matching grades from the start, and `backfill_status == "completed"` is the no-op guard. A true cursor-based resume (skip to the last processed `submission_id`) would require a `backfill_cursor` column.

**Rationale:** At the current scale (thousands to low millions of grades per override), re-process on crash is cheap and correct. If backfill runs become expensive (millions of rows), add a `backfill_cursor TEXT` column to `overrides` and resume from there.

## Prompt delimiters (Task 10)

**Decision:** Replace static `⟦` / `⟧` delimiters with per-batch randomized XML-style tags (`ans_<8hex>`). Bump `PROMPT_VERSION` from `"p1"` to `"p2"`.

**Rationale:** Randomizing tags per batch prevents predictable delimiter-escape attacks; stripping only the exact active tag leaves benign tags intact. Because `grading_config_version()` includes `prompt_version`, old `p1` cache entries become unreachable automatically—a safe fail-safe with no data corruption or migration required.

## `source_map` default layer (Task 12)

**Decision:** In `gapi/exam_box.py:resolve_exam_box_config`, fields not supplied by `exam_override`, `tenant_default`, or `global_default` are tagged `"default"` (Pydantic field default) instead of `"global"`.

**Rationale:** Provenance should distinguish values explicitly supplied by the global default layer (`"global"`) from fields that fell back to Pydantic model defaults (`"default"`). `ConfigLayer` is now `Literal["exam", "tenant", "global", "default"]`.

## Gold set (Task 1)

**Decision:** Ship clearly labeled synthetic placeholder JSONL files under `evals/gold/` (`synthetic_chemistry_en.jsonl`, `synthetic_chemistry_ar.jsonl`) for CI plumbing only.

**Rationale:** The evaluator (`python -m gapi.evals.gold`) refuses to report a pass on synthetic data unless `--allow-synthetic` is passed. Real teacher-graded gold data must replace these placeholders before claiming 97% accuracy or launching in production.
