"""J5 - pause freshness: pause file stops dispatch mid-page; tenant pause is
re-read per page. SYNTHETIC."""
from __future__ import annotations

import pathlib
import re
import threading

import pytest

import gapi.worker as worker_mod
from gapi.llm import LLMReply, MockClient, TokenUsage
from gapi.schema import Submission
from gapi.store import SqliteStore, apply_migrations

pytestmark = pytest.mark.synthetic


def _dash_reply(prompt):
    lines = re.findall(r"^(\d+)\|", prompt, re.MULTILINE)
    return LLMReply(text="\n".join(f"{i}|-" for i in lines),
                    model="mock", provider="mock",
                    usage=TokenUsage(total_tokens=10))


class _PauseOnFirstClient:
    def __init__(self, pause_path):
        self.pause_path = pause_path
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, prompt):
        with self._lock:
            self.calls += 1
            first = self.calls == 1
        if first:
            pathlib.Path(self.pause_path).write_text("pause")
        return _dash_reply(prompt)


def _setup(tmp_path, n):
    db = tmp_path / "gapi.db"
    store = SqliteStore(str(db))
    apply_migrations(store.conn)
    for i in range(n):
        store.enqueue(Submission(
            submission_id=f"S{i:03d}", student_id="STU",
            question_id="Q1", answer=f"synthetic answer {i}",
        ))
    return store


@pytest.mark.parametrize("concurrency", [1, 4])
def test_pause_file_stops_dispatch_mid_page(tmp_path, make_question, concurrency):
    q = make_question("text", question_id="Q1")
    store = _setup(tmp_path, 100)
    pause = tmp_path / "pause.flag"
    client = _PauseOnFirstClient(str(pause))
    stats = worker_mod.run_once(
        store, {"Q1": q}, lambda _q: client,
        model="mock", provider="mock",
        batch_size=20, concurrency=concurrency, pause_file=str(pause),
    )
    assert stats.paused is True
    assert client.calls <= concurrency
    assert stats.graded >= 20
    assert len(store.pending()) == 100 - stats.graded
    if concurrency == 1:
        assert client.calls == 1
        assert stats.graded == 20


class _TenantPauseSpy:
    """Delegates to a real store; scripts paused_tenants and records webhooks."""
    def __init__(self, inner, pause_after):
        self._inner = inner
        self._pause_after = pause_after
        self._calls = 0
        self.emitted = []

    def paused_tenants(self):
        self._calls += 1
        return ["t1"] if self._calls > self._pause_after else []

    def get_tenant_webhook(self, tenant_id):
        return "http://example.invalid/hook"

    def enqueue_webhook_event(self, tenant_id, payload, now_iso):
        self.emitted.append(tenant_id)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_tenant_pause_refreshed_per_page(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    inner = _setup(tmp_path, 0)
    for i in range(10):
        tid = "t1" if i % 2 == 0 else "t2"
        sid = f"{tid}/S{i:03d}"
        inner.enqueue(Submission(submission_id=sid, student_id="STU",
                                 question_id="Q1", answer=f"synthetic ans {i}"))
        inner.conn.execute("UPDATE submissions SET tenant_id=? WHERE submission_id=?",
                           (tid, sid))
    inner.conn.commit()
    # call 1 = initial read, call 2 = page 1 (both unpaused); call 3+ = t1 paused
    spy = _TenantPauseSpy(inner, pause_after=2)
    client = MockClient()
    worker_mod.run_once(
        spy, {"Q1": q}, lambda _q: client,
        model="mock", provider="mock",
        batch_size=20, concurrency=1, worker_fetch=3,
    )
    assert spy._calls >= 2, "paused_tenants must be re-read per page"
    assert spy.emitted.count("t1") == 1, "t1 webhook only before it was paused"
    remaining_t1 = [s for s in inner.pending() if s.submission_id.startswith("t1/")]
    assert len(remaining_t1) == 3, "t1 rows after the pause page must stay pending"