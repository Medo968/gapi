"""J4 - provider outage handling: consecutive-failure breaker, ProviderUnavailable,
outage backoff, rows stay pending. SYNTHETIC."""
from __future__ import annotations

import re
import threading

import pytest

import gapi.worker as worker_mod
from gapi.llm import LLMError, LLMReply, TokenUsage
from gapi.schema import Submission
from gapi.store import SqliteStore, apply_migrations

pytestmark = pytest.mark.synthetic


def _answer_count(prompt):
    return len(re.findall(r"^(\d+)\|", prompt, re.MULTILINE))


def _dash_reply(prompt):
    lines = re.findall(r"^(\d+)\|", prompt, re.MULTILINE)
    return LLMReply(text="\n".join(f"{i}|-" for i in lines),
                    model="mock", provider="mock",
                    usage=TokenUsage(total_tokens=10))


class _Always503Client:
    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, prompt):
        with self._lock:
            self.calls += 1
        raise LLMError("synthetic outage", status=503)


class _RecoverAfterNCallsClient:
    def __init__(self, fail_calls):
        self.fail_calls = fail_calls
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if self.calls <= self.fail_calls:
            raise LLMError("synthetic outage", status=503)
        return _dash_reply(prompt)


class _SmallBatchFailsClient:
    """Succeeds for full batches (>=20 answers); fails 503 for the trailing
    partial batch. Isolates a row-specific failure while other batches succeed,
    without depending on how normalize() transforms the answer text."""
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if _answer_count(prompt) < 20:
            raise LLMError("synthetic row failure", status=503)
        return _dash_reply(prompt)


def _setup_store(tmp_path, n=100, question_id="Q1"):
    db = tmp_path / "gapi.db"
    store = SqliteStore(str(db))
    apply_migrations(store.conn)
    for i in range(n):
        store.enqueue(Submission(
            submission_id=f"S{i:03d}", student_id="STU",
            question_id=question_id, answer=f"synthetic answer {i}",
        ))
    return store


def test_always_503_breaker_trips_rows_stay_pending(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    store = _setup_store(tmp_path, n=100)
    client = _Always503Client()
    stats = worker_mod.run_once(
        store, {"Q1": q}, lambda _q: client,
        model="mock", provider="mock",
        batch_size=20, concurrency=1, breaker_fails=5,
    )
    assert stats.outage is True
    assert client.calls <= 6
    assert len(store.pending()) == 100
    for i in range(100):
        assert store.get_attempts(f"S{i:03d}") == 0


def test_loop_backoff_sequence(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    store = _setup_store(tmp_path, n=50)
    client = _Always503Client()
    sleeps = []
    worker_mod.loop(
        store, {"Q1": q}, lambda _q: client,
        model="mock", provider="mock",
        batch_size=20, concurrency=1,
        interval_s=30.0, outage_backoff_max_s=900.0,
        breaker_fails=5, sleep=lambda s: sleeps.append(round(s, 1)),
        iterations=10,
    )
    expected = [30.0, 60.0, 120.0, 240.0, 480.0, 900.0, 900.0, 900.0, 900.0]
    assert sleeps == expected, f"backoff sequence wrong: {sleeps}"
    assert len(store.pending()) == 50


def test_recovery_on_later_pass(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    store = _setup_store(tmp_path, n=20)
    client = _RecoverAfterNCallsClient(fail_calls=4)
    worker_mod.loop(
        store, {"Q1": q}, lambda _q: client,
        model="mock", provider="mock",
        batch_size=20, concurrency=1,
        interval_s=1.0, outage_backoff_max_s=10.0,
        breaker_fails=5, sleep=lambda s: None, iterations=3,
    )
    assert len(store.pending()) == 0
    for i in range(20):
        assert store.get_status(f"S{i:03d}") == "auto"


def test_row_specific_failure_no_breaker(tmp_path, make_question):
    # Q1 has 25 rows: S000-S019 (one full batch of 20, succeeds) and S020-S024
    # (a partial batch of 5, always 503). Good rows in Q2 are added before each
    # pass so every pass has at least one success (R1: attempts are bumped only
    # when the pass had a success). The breaker never trips: the full batch
    # succeeds and the failing partial batch makes only 2 calls per pass.
    q1 = make_question("text", question_id="Q1")
    q2 = make_question("text", question_id="Q2")
    store = _setup_store(tmp_path, n=25)
    client = _SmallBatchFailsClient()
    for pass_no in range(1, 4):
        for i in range(20):
            store.enqueue(
                Submission(
                    submission_id=f"G{pass_no}_{i:02d}",
                    student_id="STU",
                    question_id="Q2",
                    answer=f"good answer {pass_no}-{i}",
                )
            )
        worker_mod.loop(
            store, {"Q1": q1, "Q2": q2}, lambda _q: client,
            model="mock", provider="mock",
            batch_size=20, concurrency=1,
            interval_s=1.0, outage_backoff_max_s=10.0,
            breaker_fails=5, max_attempts=3, sleep=lambda s: None, iterations=1,
        )
    for i in range(20):
        assert store.get_status(f"S{i:03d}") == "auto", f"S{i:03d} should be auto"
    for i in range(20, 25):
        sid = f"S{i:03d}"
        assert store.get_status(sid) == "review", f"{sid} should be review"
        assert "attempts_exhausted" in store.get_grade(sid).flags

def test_audit_reproduction_5_rows_4_passes(tmp_path, make_question):
    """5 rows = one batch = 2 calls/pass. With the K2 fix the pass-level
    counter tracks had_success=False and correctly treats the pass as an
    outage even when breaker_fails=5, leaving rows pending across passes."""
    q = make_question("text", question_id="Q1")
    store = _setup_store(tmp_path, n=5)
    client = _Always503Client()
    worker_mod.loop(
        store, {"Q1": q}, lambda _q: client,
        model="mock", provider="mock",
        batch_size=20, concurrency=1,
        interval_s=30.0, outage_backoff_max_s=900.0,
        breaker_fails=5, sleep=lambda s: None, iterations=4,
    )
    assert len(store.pending()) == 5
    for i in range(5):
        assert store.get_status(f"S{i:03d}") == "pending"
        assert store.get_attempts(f"S{i:03d}") == 0


def test_concurrency_8_outage_bounded(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    store = _setup_store(tmp_path, n=100)
    client = _Always503Client()
    stats = worker_mod.run_once(
        store, {"Q1": q}, lambda _q: client,
        model="mock", provider="mock",
        batch_size=20, concurrency=8, breaker_fails=5,
    )
    assert stats.outage is True
    assert client.calls <= 5 + 8
    assert len(store.pending()) == 100
    for i in range(100):
        assert store.get_attempts(f"S{i:03d}") == 0


def test_config_defaults():
    from gapi.config import Settings
    s = Settings.from_env({})
    assert s.breaker_fails == 5
    assert s.outage_backoff_max_s == 900
    s2 = Settings.from_env({"GAPI_BREAKER_FAILS": "0", "GAPI_OUTAGE_BACKOFF_MAX_S": "60"})
    assert s2.breaker_fails == 0
    assert s2.outage_backoff_max_s == 60
