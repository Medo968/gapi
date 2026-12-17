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

T0-T8 done. C1-C8 done. F1-F7 done. G1-G6 not started.
Test suite (offline): 741 passed, 1 xfailed.
C9 (live smoke) blocked: no key in the repo, spending requires Medo.
No accuracy claim is possible: the repo ships no real teacher gold set.
