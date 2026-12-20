"""H11 load test: tiny synthetic run loses nothing and survives a worker crash.

SYNTHETIC plumbing evidence only. Loopback sockets allowed (H11).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.loadtest import run_loadtest

pytestmark = pytest.mark.synthetic

SAMPLES = str(Path(__file__).resolve().parent.parent / "samples")


def test_h11_tiny_run_loses_nothing_and_survives_crash():
    report = run_loadtest(students=30, answers_per_student=10, questions=SAMPLES,
                          latency_ms=10, concurrency=4, batch_size=20,
                          client_threads=3, crash_at_call=3, max_wait=45)
    assert report["answers_acked"] == 300
    assert report["lost"] == 0
    assert report["answers_seen_graded"] == 300
    assert report["llm_calls"] >= 1
    assert report["effective_concurrency"] >= 1


def test_h11_no_crash_clean_run():
    report = run_loadtest(students=10, answers_per_student=5, questions=SAMPLES,
                          latency_ms=5, concurrency=2, batch_size=20,
                          client_threads=2, crash_at_call=0, max_wait=30)
    assert report["answers_acked"] == 50
    assert report["lost"] == 0