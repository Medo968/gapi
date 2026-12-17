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
    $env:GAPI_PROVIDER_ONLY  = "sail-research"
    $env:GAPI_MODEL          = "deepseek/deepseek-v4.1-flash"

`GAPI_PROVIDER_ONLY` defaults to `sail-research` if unset. Do not change it
without Medo's sign-off ? pinning to a different provider changes model
behaviour and pricing.

## Step 2 ? verify the model is reachable, no spend

    .\.venv\Scripts\python.exe evals\smoke_t7.py --provider openrouter

This calls GET https://openrouter.ai/api/v1/models only, and prints the SAIL
Research slug plus the pricing and supported-parameters block. It spends
nothing. Check:

- slug found
- pricing matches what Medo confirmed
- "1017" appears in the model object (if not, WARN is printed ? confirm the
  revision before spending)

## Step 3 ? one paid probe (two short calls)

    .\.venv\Scripts\python.exe evals\smoke_t7.py --provider openrouter --go

This sends two identical prompts to the pinned provider. It spends a small
amount of credit (roughly 2x the input-token price for the prompt prefix).
Checks: provider is SAIL Research, reasoning tokens are 0 on both calls,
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
These four facts are the only way to confirm the SAIL Research assumptions.

## What NOT to do

- Do not run `run_eval.py` with `--gold` unless the gold file is real
  teacher-labelled data. Rule 6.
- Do not commit `.env`. It is git-ignored; check with `git status`.
- Do not change `gapi/pricing.py` without Medo's confirmation of current
  OpenRouter prices.
