# GAPI ? Live Runbook (Phase 1, human steps)

Read this before you spend credit. Every command below was checked against
`--help` on 2026-12-17. If a flag has changed, run `--help` again first.

## Prerequisites

- An OpenRouter API key with credit: https://openrouter.ai/keys
- A completed `.env` (copied from `.env.example`) ? python-dotenv is NOT a
  dependency, so nothing loads `.env` for you; export each variable yourself.
- Python venv ready: `.\.venv\Scripts\python.exe`

## Step 1 ? export the key and provider

PowerShell:

    $env:OPENROUTER_API_KEY = "sk-or-..."
    $env:GAPI_PROVIDER_ONLY  = "modelrun"
    $env:GAPI_MODEL          = "deepseek/deepseek-v4.1-flash-1214"

`GAPI_PROVIDER_ONLY` defaults to `modelrun` if unset. Do not change it
without Medo's sign-off ? pinning to a different provider changes model
behaviour and pricing.

## Step 2 ? verify the model is reachable, no spend

    .\.venv\Scripts\python.exe evals\smoke_t7.py --provider openrouter

This calls GET https://openrouter.ai/api/v1/models only, and prints the ModelRun slug plus the pricing and supported-parameters block. It spends
nothing. Check:

- slug found
- pricing matches what Medo confirmed
- "1214" appears in the model object (if not, WARN is printed ? confirm the
  revision before spending)

## Step 3 ? one paid probe (two short calls)

    .\.venv\Scripts\python.exe evals\smoke_t7.py --provider openrouter --go

This sends two identical prompts to the pinned provider. It spends a small
amount of credit (roughly 2x the input-token price for the prompt prefix).
Checks: provider is ModelRun, reasoning tokens are 0 on both calls,
cached prompt tokens appear on call 2. FAIL lines mean stop; do not proceed
to a bigger run.

## Step 4 ? a 20-answer live run

First make sure `samples\demo_answers.jsonl` has at least 20 rows:

    (Get-Content samples\demo_answers.jsonl).Count

If it has fewer, write a synthetic 20-answer file (fields: submission_id,
student_id, answer ? no real student names or IDs, rule 8):

    @'
    import json
    from pathlib import Path
    rows = [
        {"submission_id": f"SYN-{i}", "student_id": f"STU-{i}",
         "answer": f"synthetic answer {i}"}
        for i in range(1, 21)
    ]
    Path("out/answers_20.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} synthetic answers")
    '@ | .\.venv\Scripts\python.exe -

Then the run:

    .\.venv\Scripts\python.exe -m gapi.cli grade `
        --question samples\question_ar.json `
        --answers  out\answers_20.jsonl `
        --out      out\demo_live.jsonl `
        --provider openrouter `
        --batch-size 20

Outputs written: `out\demo_live.jsonl` (final grades). The incremental
`out\demo_live.jsonl.partial` is deleted on clean exit. If it is still
present after a non-zero exit, the run crashed ? do not re-run without
handling it (see G3).

Check the printed summary: `auto=`, `review=`, `llm_errors=`, `tokens`, `cost_usd`.
This run is STILL not accuracy evidence ? accuracy requires a real teacher
gold set (`--certify-real-teacher-gold`), which the repo does not ship.

## Step 5 ? record what happened

Whatever happens, note the model returned by the provider, the exact provider
slug, the cost printed, and whether `data_collection: "deny"` was accepted.
These four facts are the only way to confirm the ModelRun assumptions.

## What NOT to do

- Do not run `run_eval.py` with `--gold` unless the gold file is real
  teacher-labelled data. Rule 6.
- Do not commit `.env`. It is git-ignored; check with `git status`.
- Do not change `gapi/pricing.py` without Medo's confirmation of current
  OpenRouter prices.

## Phase 2 live checks (API + worker + webhooks)

Every flag below was checked against `--help` (gapi.api, gapi.worker,
gapi.webhooks, evals.loadtest, evals.smoke_t7). Re-run `--help` if a flag changed.

### 1. Provider reachable, no spend

    .\.venv\Scripts\python.exe evals\smoke_t7.py --provider openrouter

GET /models only; spends nothing. Confirm the ModelRun slug, pricing, and "1214".

### 2. One paid probe

    .\.venv\Scripts\python.exe evals\smoke_t7.py --provider openrouter --go

Two short calls; small spend. Confirm provider=ModelRun, reasoning tokens 0,
cached prompt tokens on call 2. STOP on any FAIL.

### 3. Reduced live run through the running system

Use a SMALL synthetic batch (no real student names/IDs). With tenant auth on, sign
the POST (see gapi/tenant_auth.py). Start the API, post ~5 answers, run the worker
once, deliver webhooks once, then pull the grades:

    # server 1 (openrouter, tenant auth)
    $env:GAPI_PROVIDER='openrouter'; $env:GAPI_TENANT_AUTH='true'
    .\.venv\Scripts\python.exe -m gapi.api --log-level WARNING
    # server 2 (one grading pass)
    .\.venv\Scripts\python.exe -m gapi.worker --once --questions samples\question_ar.json
    # deliver any webhook notifications once
    .\.venv\Scripts\python.exe -m gapi.webhooks --once

Pull results with GET /v1/grades?cursor=&limit= (H9). Keep the batch tiny; this is
a plumbing check, NOT accuracy evidence.

### 4. Provider numbers Medo must obtain from ModelRun

Before raising GAPI_LLM_CONCURRENCY above the placeholder 4, or setting the gate:
- requests per second allowed
- tokens per minute allowed
- allowed concurrent requests
- whether prompt caching applies (and how cached tokens are billed)

Set GAPI_LLM_MAX_RPS / GAPI_LLM_MAX_TPM from those numbers (0 = unlimited). Until
confirmed, keep GAPI_LLM_CONCURRENCY=4 and the gate at 0.

### 5. Outage drill (J4, no spend)

Simulate a provider outage to verify the breaker and backoff. Point the worker at a
closed local port with `GAPI_PROVIDER=ollama` and `GAPI_OLLAMA_URL=http://127.0.0.1:9999`
(a port where nothing is listening). Enqueue a few synthetic answers (no real student
names/IDs, rule 8), then run the worker once:

    $env:GAPI_PROVIDER='ollama'; $env:GAPI_OLLAMA_URL='http://127.0.0.1:9999'
    $env:GAPI_BREAKER_FAILS='5'; $env:GAPI_OUTAGE_BACKOFF_MAX_S='60'
    .\.venv\Scripts\python.exe -m gapi.worker --once --questions samples\question_ar.json

Expected: the worker logs `worker: provider outage (...)` and returns with all rows still
`pending`. Check `store.pending()` to confirm nothing was saved as `review`. The rows will
be retried on the next pass when the provider recovers.

Alternatively, use `MockClient` with a responder that raises `LLMError(status=503)` for
the first N calls, then succeeds. This is synthetic and spends nothing.

### 6. Pause drill (J5, no spend)

Verify that the pause file stops dispatch mid-page. With the worker running (mock provider,
no key, no spend), create the pause file while it's grading:

    $env:GAPI_PROVIDER='mock'; $env:GAPI_PAUSE_FILE='D:\GAPISP\pause.flag'
    .\.venv\Scripts\python.exe -m gapi.worker --questions samples\question_ar.json
    # in another terminal:
    echo pause > D:\GAPISP\pause.flag
    # wait a few seconds, then:
    Remove-Item D:\GAPISP\pause.flag

Expected: the worker logs `worker: pause file present; stopping pass` and sleeps
`interval_s`. When you remove the file, it resumes on the next pass. Rows graded before
the pause are saved; rows after the pause stay `pending`.

### 7. Synthetic load test (no spend, plumbing only)

    .\.venv\Scripts\python.exe -m evals.loadtest --students 30 --answers-per-student 10 `
        --llm-latency-ms 10 --concurrency 4 --crash-at-call 3

Prints "SYNTHETIC: plumbing and relative behaviour only, not production capacity".
lost must be 0. Capacity numbers are NOT a production claim.

## Phase 2 - the running system (API + worker)

Server 1 (ingest): `python -m gapi.api` - accepts submissions, writes to WAL + DB, no model calls.
Server 2 (grader): `python -m gapi.worker --once --questions <file|dir>` - grades pending rows.
Analytics: functions in gapi/analytics.py; no CLI yet.

### Smoke test (mock, no key, no spend)

    Remove-Item gapi.db -ErrorAction SilentlyContinue
    $job = Start-Job { Set-Location D:\GAPISP; $env:GAPI_PROVIDER='mock'; $env:GAPI_STORE_PATH='D:\GAPISP\gapi.db'; .\.venv\Scripts\python.exe -m gapi.api --log-level WARNING }
    # wait for /readyz, POST two answers, stop the job, then:
    .\.venv\Scripts\python.exe -m gapi.worker --once --questions samples\question_ar.json

### Endpoints

- POST /v1/submissions - body {"submissions": [{submission_id, student_id, question_id, answer}]}
- GET  /v1/submissions/{id} - status (pending | auto | review)
- GET  /v1/grades/{id} - full Grade record
- GET  /healthz, /readyz, /metrics - always open (LB probes)

/v1/* requires Authorization: Bearer <token> when GAPI_REQUIRE_AUTH=true.

### Env vars (read by Settings.from_env)

- GAPI_STORE_PATH (gapi.db), GAPI_WAL_ROOT (unset), GAPI_PROVIDER (mock)
- GAPI_MODEL (per provider; openrouter default deepseek/deepseek-v4.1-flash-1214)
- GAPI_PROVIDER_ONLY (modelrun), OPENROUTER_API_KEY (required if openrouter)
- GAPI_BATCH_SIZE (20..50), GAPI_INTERVAL_S (30; long-running loop, was 3600)
- GAPI_HOST/GAPI_PORT (127.0.0.1:8000)
- GAPI_API_TOKEN, GAPI_REQUIRE_AUTH (false)

### Exit codes

- python -m gapi.api: 0 clean, 2 ConfigError
- python -m gapi.worker: 0 clean, 2 config/bad --questions, 3 LLMFatalError, 4 storage,
  5 budget cap, 6 worker lock (another worker running, or lock lost)
- python -m gapi.webhooks: 0 clean, 2 ConfigError

### Tier semantics on a Grade

- tier 0 - cache hit or teacher override (no model call)
- tier 1 - deterministic zero (empty or symbol-only answer; flag "empty")
- tier 2 - LLM graded (flag "retried" on the second attempt)
- tier 3 - status="review" for any reason

### Two-box status

- Postgres (PgStore) is wired; the API uses per-thread connections (H6b).
- WAL uploader runs as gapi-wal-uploader.timer; replay_into_store runs at API startup.
- The worker is a long-running loop with a single-worker advisory lock (H8).
- modelrun live smoke not done; MODELRUN prices in pricing.py unverified.
