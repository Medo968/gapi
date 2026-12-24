# Deployment - 2-server layout

Assumes Linux + systemd + Postgres 14+. No Docker.

## Layout

- **Server 1** - API + wal_uploader
- **Server 2** - worker (long-running service) + analytics (on-demand)
- Both share the same Postgres (`GAPI_STORE_PATH`)

## Postgres connections (H6b)

The API uses one Postgres connection per request thread: up to about 40
connections per API process (the default FastAPI/Starlette threadpool),
opened lazily and all closed on shutdown. The worker keeps a single
connection (shared with its cache store). Postgres `max_connections` must
cover every API process plus the worker (e.g. 2 API processes -> about
2*40 + 1 connections, with headroom for admin and monitoring).

## Install (both servers, adapted)

    sudo useradd -r -s /usr/sbin/nologin gapi
    sudo mkdir -p /opt/gapi /etc/gapi /var/lib/gapi/wal /var/lib/gapi/wal-storage
    sudo chown -R gapi:gapi /opt/gapi /var/lib/gapi
    sudo -u gapi python3.11 -m venv /opt/gapi/.venv
    sudo -u gapi /opt/gapi/.venv/bin/pip install /opt/gapi
    sudo cp deploy/*.service /etc/systemd/system/
    sudo cp deploy/api.env.example /etc/gapi/api.env       # server 1
    sudo cp deploy/worker.env.example /etc/gapi/worker.env # server 2
    sudo chmod 0600 /etc/gapi/api.env /etc/gapi/worker.env
    sudo nano /etc/gapi/api.env      # fill REPLACE_ME
    sudo nano /etc/gapi/worker.env   # fill REPLACE_ME
    sudo systemctl daemon-reload

    # server 1
    sudo systemctl enable --now gapi-api.service
    sudo systemctl enable --now gapi-wal-uploader.timer

    # server 2
    sudo systemctl enable --now gapi-worker.service
    sudo systemctl enable --now gapi-webhooks.service   # exactly ONE instance

## Health / metrics

- GET /healthz  -> 200 {"status":"ok"} - LB liveness (no auth)
- GET /readyz   -> 200 {"status":"ready"} or 503 if store ping fails
- GET /metrics  -> Prometheus text (no auth)

## Overlap protection

The worker is a single long-running loop (`Type=simple`), not an hourly oneshot.
A Postgres session-level advisory lock (`pg_try_advisory_lock`, fixed 64-bit key)
guards against a second worker: `main` exits 6 if the lock is held, and re-acquires
after any reconnect (exit 6 if lost). SQLite/in-memory locks are a no-op. The old
hourly oneshot used `flock` + `TimeoutStartSec=3600` and would have been killed by
systemd after 60 minutes mid-run; the loop service has no such timeout.

## Failure handling

- psycopg.OperationalError mid-batch -> reconnect + retry once (P2-23)
- reconnect fails or retry also raises -> worker exits 4 (STORAGE FATAL)
- LLM 401/402/404 -> worker exits 3 (FATAL)
- Provider 5xx / transport -> per-batch retry; exhausted -> review/llm_error

Worker exit codes: 0 clean, 2 config/question error, 3 fatal LLM, 4 storage,
5 budget cap, 6 worker lock (another worker running, or lock lost). systemd
`RestartPreventExitStatus=2 3 5 6` stops restart loops on those; 4 and crashes restart.

## Before going live

- [ ] Live smoke `smoke_t7.py --provider openrouter` (free) then `--go`
- [ ] Pricing in pricing.py matches the live response (currently provisional)
- [ ] data_collection: "deny" accepted by ModelRun
- [ ] Postgres password is long/random, not 1411
- [ ] GAPI_REQUIRE_AUTH=true + strong GAPI_API_TOKEN
- [ ] Load balancer rate limit in front of the API
- [ ] PgBouncer in front of Postgres (100K HTTP conns -> PgBouncer -> few hundred PG conns)
- [ ] Postgres daily base backup to Object Storage; GAPI_STORAGE_ROOT backed up off-box

## Webhooks (H10)

Run exactly ONE `gapi-webhooks.service` instance (delivery is not idempotent across
instances; a second instance could double-deliver). It shares `/etc/gapi/worker.env`
and the same Postgres as the worker. `GAPI_WEBHOOK_INTERVAL_S` (default 15) sets the
delivery loop interval. A webhook only notifies "new grades are available"; the tenant
pulls them via `GET /v1/grades`. There is a small DNS-rebinding window between the
netguard URL check and the connection; delivery re-validates right before connecting.

## Files in deploy/

- gapi-api.service            - server 1 ingest API
- gapi-wal-uploader.service + gapi-wal-uploader.timer - server 1 WAL upload
- gapi-worker.service         - server 2 long-running grader loop (Type=simple)
- gapi-webhooks.service       - server 2 webhook delivery loop (run ONE instance)
- api.env.example / worker.env.example - env templates (copy to /etc/gapi/*.env)
- gapi-worker.timer was REMOVED in H8 (the hourly oneshot would be killed after 60 min).

Env vars: see .env.example and deploy/*.env.example. New in Fix Pass 6:
GAPI_LLM_CONCURRENCY / GAPI_LLM_MAX_RPS / GAPI_LLM_MAX_TPM (H7),
GAPI_WORKER_FETCH / GAPI_FLUSH_EVERY / GAPI_MAX_ATTEMPTS / GAPI_INTERVAL_S=30 (H8),
GAPI_WEBHOOK_INTERVAL_S (H10). New in Fix Pass 7:
GAPI_RUN_TOKEN_CAP (J2, worker exit 5 at cap),
GAPI_BREAKER_FAILS / GAPI_OUTAGE_BACKOFF_MAX_S (J4, provider outage breaker),
GAPI_WEBHOOK_CONCURRENCY (J7, webhook delivery threads).

## Run token cap (J2)

`GAPI_RUN_TOKEN_CAP` (default 0 = unlimited) caps LLM tokens counted since the
worker process started. `worker.main` creates one Budget and every Pipeline in
every pass shares it. At the cap the worker exits 5 and systemd does NOT restart
it (`RestartPreventExitStatus` already lists 5): the operator raises the cap and
restarts the service. In-flight calls may overshoot the cap by up to
`GAPI_LLM_CONCURRENCY` batches.

## Provider outages (J4)

The worker has a consecutive-failure breaker (`GAPI_BREAKER_FAILS`, default 5,
0 = off). It counts consecutive failed LLM calls (5xx / transport errors after
the client's own retries; 400/413/422 content rejections and dirty/truncated
replies do not count) since the last successful call. When the count reaches the
threshold and no call has succeeded yet in the current `grade()` call, the
Pipeline raises `ProviderUnavailable` and stops dispatching. In-flight calls
finish; their results are handled normally; no new calls start.

`run_once` catches `ProviderUnavailable`, flushes any already-handled grades,
logs one warning with the number of rows left, and returns `RunStats(outage=True)`.
It does NOT bump attempts for that page: the rows stay `pending` and are retried
on a later pass. The whole pass stops (it does not try the next question).

`loop` backs off on outage passes: it sleeps
`min(interval_s * 2**k, GAPI_OUTAGE_BACKOFF_MAX_S)` where `k` counts consecutive
outage passes and resets to 0 after any pass without an outage. A normal idle
pass still sleeps `interval_s`. An outage never exits the worker.

Read the log line `worker: provider outage (...); N row(s) left pending, stopping
pass` as "the provider is unreachable; these N students are waiting, not marked
review." `attempts_exhausted` now means the row itself failed repeatedly while
the provider was up (row-specific), not that the provider was down.

The CLI and `run_eval.py` keep the breaker off (`breaker_fails=0`).

## Pause freshness (J5)

The worker re-reads `store.paused_tenants()` at the start of every page (not once per
pass), so pausing a tenant mid-pass takes effect at the next page boundary. The pause
file (`GAPI_PAUSE_FILE`) is checked between pages (existing H8 behavior) and before
every batch dispatch (J5): when the file appears, the Pipeline raises `Paused`, the worker
flushes the buffer, logs once, and returns `RunStats(paused=True)`. The loop then sleeps
`interval_s` and re-checks on the next pass. The pause file stops NEW dispatch; in-flight
calls finish and their results are saved normally.

## Pending query performance (J6)

Migration 7 adds a partial index `idx_submissions_pending ON submissions (question_id, id)
WHERE status = 'pending'` to both SQLite and Postgres (old indexes kept). The worker uses
`pending_question_ids()` (sorted distinct qids) and `count_pending(question_id)` (cheap
COUNT) to check for unknown question ids only on idle passes (no work for known questions),
instead of loading up to `worker_fetch` full answers every pass. This keeps the unknown-
question check O(1) during spikes.

## Webhook concurrency (J7)

The webhook delivery loop (`gapi-webhooks.service`) now uses a `ThreadPoolExecutor`
(`GAPI_WEBHOOK_CONCURRENCY`, default 4, valid 1..32). Only the HTTP call runs in a pool
thread; all store reads/writes (fetch due events, mark delivered, bump attempts, set dead,
netguard re-validation) stay on the calling thread, same rule as H7. At most one in-flight
event per tenant (schedule by tenant, skip if busy). Retry delays and the dead-after-8 rule
are unchanged. Serial delivery (concurrency=1) is still supported for debugging.

## K1 routing and K2/R1 outage behaviour

- K1: the worker loads the injection word list at startup. A missing,
  unreadable or empty list exits with status 2. A question with `pass_mark`
  set routes answers near the mark to `review` (`near_pass_mark`), and a
  question with `length_max` set routes over-long answers to `review`
  (`unusual_length`).
- K2/R1: a provider outage (breaker trips and the probe batch also fails)
  ends the pass with `outage=True`; attempts are bumped only if at least one
  call succeeded during the pass, and rows that reach `max_attempts` are
  graded `review` with `attempts_exhausted`. A poisoned batch that trips the
  breaker but is followed by a successful probe is treated as a transient
  row failure, not an outage, so other rows keep being graded.

## Cache scope migration (GAPISP v2.0 Task 5)

Cache entries written before the scope parameter existed used the 6-part hash
(scope=None). Task 3 added scope to the hash input for exam-box-driven pipelines
(tenant_id for tenant_isolated, "GLOBAL" for global_exam). Old entries therefore
become unreachable from exam-box code — a safe fail-safe, not a bug: no data
corruption, no cross-tenant leak. Legacy Pipeline instances constructed without
an exam_box still compute scope=None and still hit old entries. No data migration
is required.

Optional cleanup to reclaim space during an upgrade (the cache is a hot-path
optimisation and rebuilds naturally):

    DELETE FROM cache_entries;

## Admin plane (GAPISP v2.0 Task 6A)

- New env var: `GAPI_ADMIN_TOKEN`.
- All admin routes live under `/admin/*` and require the header
  `X-Admin-Token: <token>` (checked via `hmac.compare_digest`).
- If `GAPI_ADMIN_TOKEN` is unset, every `/admin/*` route returns `503`
  (`{"detail": "admin disabled"}`). Tenant HMAC credentials never grant admin
  access.
- MFA and VPN enforcement belong at the deployment/network layer, not in
  application code. Treat `X-Admin-Token` as a first line of defense; the
  private network / VPN / MFA layer is primary.
- Migration 11 adds three tables on both SQLite and Postgres: `system_state`
  (persistent `global_paused` switch), `admin_audit_log` (append-only audit
  trail for admin/config/override mutations), and `provider_health` (updated on
  worker breaker open/closed transitions).
- Persistent global pause (`POST /admin/pause` with `scope="global"`) returns
  `503` on `POST /v1/submissions` and raises `Paused` in `worker.run_once`.
  The file-based `GAPI_PAUSE_FILE` mechanism remains active alongside it.
- Per-exam-box pause (`POST /admin/pause` with `scope="exam"`) rejects matching
  submissions with `rejected[].reason == "exam_paused"` and causes the worker
  to skip that exam box's questions. Per-tenant pause continues to return `403`.

## Durable acknowledge path

- `POST /v1/submissions` appends incoming items to the local per-UTC-hour WAL
  file (`wal-{YYYYMMDDHH}.jsonl`, fsynced per write) and then commits them to
  the configured store via `store.enqueue_many_checked(...)`.
- HTTP `202` is returned **only after** `store.enqueue_many_checked(...)`
  commits.
- In single-node deployments using SQLite, the local file is the durable store.
  In multi-node deployments (Server 1 + Ingest Node 2), **every ingest node and
  worker must point `GAPI_STORE_PATH` at the same managed Postgres instance**;
  the local WAL file is a node-local recovery aid, not shared replication.

## Queue durability design (Task 8)

This project accepts **Option B: hardened Postgres queue** instead of adding
Redis/RabbitMQ infrastructure.

- **Why not Redis/RabbitMQ yet**: managed Postgres already satisfies the
  durable-acknowledge-before-202 rule and handles the current target scale
  without introducing new operational dependencies or dual-write failure modes.
  Redis hot caching is deferred; `SqliteCacheStore` / `PgCacheStore` (via
  `open_cache(store)`) provide the durable cache layer today.
- **Multi-worker safety (`FOR UPDATE SKIP LOCKED`)**: `PgStore.pending_page`
  uses `ORDER BY id ASC LIMIT %s FOR UPDATE SKIP LOCKED`, allowing concurrent
  Postgres workers to drain distinct rows without double-processing.
- **Visibility timeouts & crash recovery (`queue_claims`)**: Migration 12 adds
  `queue_claims` (`submission_id`, `worker_id`, `claimed_at`, `expires_at`) and
  `idx_claims_expires`. Workers claim each fetched page (default
  `GAPI_WORKER_FETCH=500`, `GAPI_CLAIM_TTL_S=600`), release claims in a
  `finally` block, and call `expire_claims()` at pass start so a crashed worker's
  ungraded rows become eligible again once the TTL expires.
- **Dead-letter queue (`dead_letter_submissions`)**: Migration 12 adds
  `dead_letter_submissions`. When a row hits `max_attempts` while the provider
  is healthy (K2/R1 contract), the worker records it in
  `dead_letter_submissions` and saves a `status='review'` grade with
  `attempts_exhausted` so it leaves the pending queue. Admins inspect dead
  letters via `GET /admin/dead-letter`.
- **Retry-storm protection**: `submissions.submission_id` has a `UNIQUE`
  constraint and `enqueue_many_checked` is idempotent by `(submission_id,
  content_hash)`, so repeated retries produce at most one submission row and one
  grade.
- **New/changed env vars**: `GAPI_WORKER_FETCH` default lowered from `20000` to
  `500`; added `GAPI_CLAIM_TTL_S` (default `600`) and optional `GAPI_WORKER_ID`.

## Student result links (Task 11)

- **New env var**: `GAPI_RESULT_LINK_SECRET`. Required for both minting and
  verification; if unset, `POST /v1/students/{submission_id}/result-link` and
  `GET /v1/student-results/{raw_token}` return `503`.
- **Token format & HMAC binding**:
  `base64url(nonce_16_bytes) + "." + base64url(hmac_sha256(secret, nonce + "\n" + submission_id + "\n" + tenant_id))`.
  The database (`student_result_tokens`, Migration 13) stores only
  `sha256(raw_token)` in `token_hash` — raw tokens are returned once at mint
  time and are never logged or exposed on `/admin/result-links`.
- **Defense in depth**: verification checks the hashed DB row (existence,
  revocation, expiry) **and** recomputes the HMAC binding over
  `(nonce, submission_id, tenant_id)` with `hmac.compare_digest`. Invalid,
  expired, and revoked tokens all return the same `404` response body.
- **Rate limiting**: minting (`10/min/tenant`) and fetching
  (`1 req / 2s / token_hash`) are enforced in-memory per worker process.

## Per-exam daily token budget & auto-pause (Task 11)

- Migration 14 adds `exam_token_usage (tenant_id, exam_id, day, tokens_used,
  last_updated)` as the source of truth for daily per-exam token usage in UTC
  (`YYYY-MM-DD`). `ExamBoxConfig.tokens_used_today` is retained as a display
  snapshot.
- When `exam_box.daily_token_budget > 0` and `tokens_used >= daily_token_budget`,
  the worker raises `ExamBudgetExceeded` (subclass of `BudgetExceeded`), stops
  processing that exam box for the pass (other exams continue), and **auto-pauses**
  the exam box (`is_paused = True`).
- **Manual resume required**: day rollover resets `exam_token_usage` for the new
  UTC day to `0`, but does **not** automatically unpause an auto-paused exam box.
  An operator must resume via `POST /admin/pause` with
  `{"scope": "exam", "tenant_id": ..., "exam_id": ..., "paused": false}`, and
  can optionally clear today's counter via
  `POST /admin/exam-boxes/{tenant_id}/{exam_id}/token-usage/reset` (audited as
  `token_usage.reset`).

## Final deployment checklist

- [ ] `GAPI_STORE_PATH` is a **shared Postgres DSN** in multi-node deployments (SQLite is single-node only).
- [ ] `GAPI_ADMIN_TOKEN` is set to a strong random value.
- [ ] `GAPI_RESULT_LINK_SECRET` is set to a strong random value.
- [ ] `GAPI_PROVIDER=openrouter` with `OPENROUTER_API_KEY` set and `GAPI_PROVIDER_ONLY=together` for the Together pin.
- [ ] `GAPI_PROVIDER_FALLBACK` is set if a secondary provider is available.
- [ ] Questions source configured: either `GAPI_QUESTIONS` (file-based) or `--questions-from-store` (Task 4)—pick one.
- [ ] `GAPI_TENANT_AUTH=true`.
- [ ] Schema migration check: `schema_migrations` has versions **1–14** applied (Task 11 added 13 and 14).
- [ ] `GAPI_PAUSE_FILE` is configured for emergency stop.

## Smoke test (end-to-end)

1. Check API liveness and readiness: `GET /healthz` (`200`), `GET /readyz` (`200`).
2. Register an exam box via `POST /v1/exams` and a question via `POST /v1/questions` (with HMAC tenant auth headers).
3. Submit a test answer via `POST /v1/submissions` and confirm `202` is returned.
4. Wait for the worker loop to process the row (or check `GET /admin/queue-health` with `X-Admin-Token`).
5. Fetch the grade via `GET /v1/grades/{submission_id}` and confirm `score`, `item_ids`, `rubric_version`, `provider`, `model`, `prompt_version`, and `tier` are populated.

