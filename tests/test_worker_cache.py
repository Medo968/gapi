"""Phase 2 task 7 - worker uses a persistent cache across hourly runs.

Before this task, worker.run_once() built Pipeline without cache=, so every
run used InMemoryCache and lost all grades when the call returned. Identical
answers in different hours were re-graded and re-paid.

After this task, run_once() and loop() accept cache=; when None, they infer
SqliteCacheStore from store.conn if the store exposes one, otherwise fall
back to InMemoryCache.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest

from gapi.llm import MockClient
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore, SqliteStore, apply_migrations
from gapi.worker import loop, run_once

pytestmark = pytest.mark.synthetic


class _CountingClient:
    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return self.inner.complete(prompt)


def _sub(sid, qid, answer):
    return Submission(
        submission_id=sid, student_id="STU", question_id=qid, answer=answer,
    )


@pytest.fixture
def sqlite_store():
    s = SqliteStore(":memory:")
    apply_migrations(s.conn)
    yield s
    s.close()


# ---- cross-hour dedup via SqliteCacheStore ----

def test_same_answer_across_two_runs_is_graded_once(make_question, sqlite_store):
    q = make_question("text")
    counting = _CountingClient(MockClient(mode="full"))

    sqlite_store.enqueue(_sub("S1", q.question_id, "same answer"))
    run_once(
        sqlite_store, {q.question_id: q},
        lambda _question: counting,
        model="mock", provider="mock", batch_size=20,
    )
    calls_after_first = counting.calls

    sqlite_store.enqueue(_sub("S2", q.question_id, "same answer"))
    run_once(
        sqlite_store, {q.question_id: q},
        lambda _question: counting,
        model="mock", provider="mock", batch_size=20,
    )

    assert calls_after_first == 1, f"first run should make one call, got {calls_after_first}"
    assert counting.calls == 1, (
        f"second run should be a cache hit; total calls={counting.calls}"
    )
    assert sqlite_store.get_status("S1") == "auto"
    assert sqlite_store.get_status("S2") == "auto"
    g2 = sqlite_store.get_grade("S2")
    assert g2 is not None
    assert g2.item_ids == ["R1", "R2"]
    assert "cache_hit" in g2.flags


def test_in_memory_store_cannot_dedup_across_runs(make_question):
    """Baseline: without a persistent store, the same answer costs again."""
    q = make_question("text")
    store = InMemorySubmissionStore()
    counting = _CountingClient(MockClient(mode="full"))

    store.enqueue(_sub("S1", q.question_id, "same answer"))
    run_once(store, {q.question_id: q}, lambda _question: counting,
             model="mock", provider="mock", batch_size=20)

    store.enqueue(_sub("S2", q.question_id, "same answer"))
    run_once(store, {q.question_id: q}, lambda _question: counting,
             model="mock", provider="mock", batch_size=20)

    assert counting.calls == 2, "InMemoryCache is per-Pipeline, so both runs pay"


# ---- explicit cache argument ----

def test_explicit_cache_argument_is_used(make_question):
    from gapi.cache import InMemoryCache
    q = make_question("text")
    store = InMemorySubmissionStore()
    cache = InMemoryCache()
    counting = _CountingClient(MockClient(mode="full"))

    store.enqueue(_sub("S1", q.question_id, "same answer"))
    run_once(store, {q.question_id: q}, lambda _question: counting,
             model="mock", provider="mock", batch_size=20, cache=cache)

    store.enqueue(_sub("S2", q.question_id, "same answer"))
    run_once(store, {q.question_id: q}, lambda _question: counting,
             model="mock", provider="mock", batch_size=20, cache=cache)

    assert counting.calls == 1, "explicit cache must persist across run_once calls"


# ---- loop passes the same cache through every iteration ----

def test_loop_reuses_cache_across_iterations(make_question, sqlite_store):
    q = make_question("text")
    counting = _CountingClient(MockClient(mode="full"))
    store = sqlite_store

    store.enqueue(_sub("S1", q.question_id, "same answer"))

    def fake_sleep(secs):
        store.enqueue(_sub(f"S{int(secs)}", q.question_id, "same answer"))

    loop(
        store, {q.question_id: q}, lambda _question: counting,
        model="mock", provider="mock", interval_s=100,
        sleep=fake_sleep, iterations=2,
    )

    assert counting.calls == 1, (
        f"loop must reuse the same cache across iterations; got {counting.calls} calls"
    )
    assert store.get_status("S1") == "auto"
    assert store.get_status("S100") == "auto"
