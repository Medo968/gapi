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
## Phase 2 - the running system (API + worker)

Phase 1 is the offline grading core (`python -m gapi.cli grade`). Phase 2 wraps it in an HTTP API and a worker process that share one database.

### What runs where

- **Server 1 (ingest)** - `python -m gapi.api` - accepts submissions, writes to WAL + DB. No model calls.
- **Server 2 (grader)** - `python -m gapi.worker --once --questions <file-or-dir>` - grades pending rows.
- **Server 2 (analytics)** - functions in `gapi/analytics.py`; no CLI yet.

### One-machine smoke test (mock provider, no key, no spend)

```powershell
Remove-Item gapi.db -ErrorAction SilentlyContinue
$job = Start-Job -ScriptBlock {
    Set-Location D:\GAPISP
    $env:GAPI_PROVIDER = "mock"
    $env:GAPI_STORE_PATH = "D:\GAPISP\gapi.db"
    .\.venv\Scripts\python.exe -m gapi.api --log-level WARNING
}
# wait for /readyz, POST two answers, stop the job, then:
$env:GAPI_PROVIDER = "mock"
$env:GAPI_STORE_PATH = "D:\GAPISP\gapi.db"
.\.venv\Scripts\python.exe -m gapi.worker --once --questions samples\question_ar.json
Expected: POST -> accepted=SMOKE-1,SMOKE-2; worker logs questions=1 pending=2 graded=2; SQLite shows SMOKE-1 tier=2 score=0.0 and SMOKE-2 tier=1 flags=[empty].
## Phase 2 - the running system (API + worker)

Phase 1 is the offline grading core (`python -m gapi.cli grade`). Phase 2 wraps it in an HTTP API and a worker process that share one database.

### What runs where

- **Server 1 (ingest)** - `python -m gapi.api` - accepts submissions, writes to WAL + DB. No model calls.
- **Server 2 (grader)** - `python -m gapi.worker --once --questions <file-or-dir>` - grades pending rows.
- **Server 2 (analytics)** - functions in `gapi/analytics.py`; no CLI yet.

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
- GAPI_BATCH_SIZE (20..50), GAPI_INTERVAL_S (3600)
- GAPI_HOST/GAPI_PORT (127.0.0.1:8000)
- GAPI_API_TOKEN, GAPI_REQUIRE_AUTH (false)

### Exit codes

- python -m gapi.api: 0 clean, 2 ConfigError
- python -m gapi.worker: 0 clean, 2 config or bad --questions, 3 LLMFatalError

### Tier semantics on a Grade

- tier 0 - cache hit or teacher override (no model call)
- tier 1 - deterministic zero (empty or symbol-only answer; flag "empty")
- tier 2 - LLM graded (flag "retried" on the second attempt)
- tier 3 - status="review" for any reason

### Not yet wired for two boxes

- SQLite is single-machine; PgStore is the next blocker
- upload_closed_files has no running loop
- replay_into_store has no startup hook
- modelrun live smoke not done; MODELRUN prices in pricing.py unverified
