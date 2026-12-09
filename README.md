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

Phase 1 build complete — 644 tests, all 10 cards done.

| Card | State |
|---|---|
| T0 skeleton | done |
| T1 schema + rubric + samples | done |
| T2 normalize (F1-F5, F8, section-3 amendment applied) | done |
| T3 hashing + cache | done |
| T4 scoring | done |
| T5 prompts | done |
| T6 parser | done |
| T7 clients (offline + Ollama live) | done |
| T8 router + pipeline | done |
| T9 eval harness + 36+3 corpus | done |
| T10 CLI | done |

## Live provider

Default local provider: **Ollama**, model `medo-fast:latest`.
Locked production target — **DeepSeek V4.1 Flash via OpenRouter / Together** —
is unproven end-to-end (smoke steps B/C/D require an OpenRouter key with credit).
Local grades are plumbing, not accuracy evidence.

## Accuracy gate

The 97% within-tolerance gate cannot be assessed yet. Section 5 needs a real
teacher gold set (>=300 test answers per subject) on a real question and a
tolerance semantics decision. Until then, `evals/run_eval.py` runs in
PLUMBING mode only.
