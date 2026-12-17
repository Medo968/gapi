"""Phase 2 task 3 - hourly grader worker.

Reads pending submissions from SubmissionStore, groups by question_id, runs
Pipeline.grade() per question (which dedups within the run), writes grades
back via store.save_grade(). LLMFatalError propagates: the caller must alert
and stop, not mark everything review.

Dedup is per-run only: InMemoryCache is used internally (the pipeline's
default). Cross-hour dedup needs a persistent CacheStore (task 5).

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest

from gapi.llm import LLMFatalError, MockClient
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore
from gapi.worker import RunStats, loop, run_once

pytestmark = pytest.mark.synthetic

QID = "SYNTHETIC-Q1"


def _sub(sid, qid=QID, answer="a", student="STU"):
    return Submission(
        submission_id=sid, student_id=student, question_id=qid, answer=answer,
    )


class _CountingClient:
    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return self.inner.complete(prompt)


def _full_factory(holder):
    """Factory that records the counting client it creates."""
    def factory(question):
        c = _CountingClient(MockClient(mode="full"))
        holder.append((question.question_id, c))
        return c
    return factory


# ---- run_once: happy path ----

def test_run_once_grades_pending_and_writes_back(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", qid=q.question_id, answer="alpha"))
    store.enqueue(_sub("S2", qid=q.question_id, answer="beta"))

    holder = []
    stats = run_once(
        store, {q.question_id: q}, _full_factory(holder),
        model="mock", provider="mock", batch_size=20,
    )

    assert isinstance(stats, RunStats)
    assert stats.questions == 1
    assert stats.pending == 2
    assert stats.graded == 2
    assert store.get_status("S1") == "auto"
    assert store.get_status("S2") == "auto"
    g1 = store.get_grade("S1")
    assert g1 is not None
    assert g1.item_ids == ["R1", "R2"]
    assert len(holder) == 1
    assert holder[0][1].calls == 1


def test_run_once_dedups_identical_answers_within_one_run(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", qid=q.question_id, answer="same answer"))
    store.enqueue(_sub("S2", qid=q.question_id, answer="same answer"))

    holder = []
    stats = run_once(
        store, {q.question_id: q}, _full_factory(holder),
        model="mock", provider="mock", batch_size=20,
    )

    assert holder[0][1].calls == 1, "two identical answers must share one LLM call"
    assert stats.graded == 2, "both submissions must still get a grade"
    assert store.get_status("S1") == "auto"
    assert store.get_status("S2") == "auto"


def test_run_once_handles_multiple_questions(make_question):
    qa = make_question("text", question_id="QA")
    qb = make_question("text", question_id="QB")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", qid="QA", answer="alpha"))
    store.enqueue(_sub("S2", qid="QB", answer="beta"))

    holder = []
    stats = run_once(
        store, {"QA": qa, "QB": qb}, _full_factory(holder),
        model="mock", provider="mock", batch_size=20,
    )

    assert stats.questions == 2
    assert stats.pending == 2
    assert stats.graded == 2
    assert len(holder) == 2
    assert store.get_status("S1") == "auto"
    assert store.get_status("S2") == "auto"


def test_run_once_skips_unknown_question(make_question):
    q = make_question("text", question_id="QA")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", qid="QA", answer="alpha"))
    store.enqueue(_sub("S2", qid="QB", answer="beta"))

    holder = []
    stats = run_once(
        store, {"QA": q}, _full_factory(holder),
        model="mock", provider="mock", batch_size=20,
    )

    assert stats.questions == 1
    assert stats.pending == 1
    assert stats.graded == 1
    assert store.get_status("S1") == "auto"
    assert store.get_status("S2") == "pending", "unknown question must stay untouched"


# ---- run_once: no-op / fatal ----

def test_run_once_with_no_pending_is_a_noop(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()

    def factory(question):
        raise AssertionError("client factory must not be called when nothing is pending")

    stats = run_once(
        store, {q.question_id: q}, factory,
        model="m", provider="p", batch_size=20,
    )
    assert stats.questions == 0
    assert stats.pending == 0
    assert stats.graded == 0


class _FatalClient:
    def complete(self, prompt):
        raise LLMFatalError("HTTP 401: bad key", status=401, attempts=1)


def test_run_once_propagates_fatal_error(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", qid=q.question_id, answer="alpha"))

    def factory(question):
        return _FatalClient()

    with pytest.raises(LLMFatalError):
        run_once(store, {q.question_id: q}, factory,
                 model="m", provider="p", batch_size=20)
    assert store.get_status("S1") == "pending", "fatal error must leave rows pending"


# ---- loop ----

def test_loop_runs_once_per_iteration_and_sleeps_between(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.enqueue(_sub("S1", qid=q.question_id, answer="alpha"))

    holder = []
    sleeps = []

    def fake_sleep(secs):
        sleeps.append(secs)
        if len(sleeps) == 1:
            store.enqueue(_sub("S2", qid=q.question_id, answer="beta"))

    loop(
        store, {q.question_id: q}, _full_factory(holder),
        model="mock", provider="mock", interval_s=3600,
        sleep=fake_sleep, iterations=2,
    )

    assert sleeps == [3600]
    assert store.get_status("S1") == "auto"
    assert store.get_status("S2") == "auto"
    assert len(holder) == 2, "one client per iteration per question"
