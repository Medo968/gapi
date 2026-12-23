"""R1 - poisoned rows must not starve the queue. SYNTHETIC."""
from __future__ import annotations
import re
import pytest

import gapi.worker as worker_mod
from gapi.llm import LLMError, LLMReply, TokenUsage
from gapi.schema import Submission
from gapi.store import SqliteStore, apply_migrations

pytestmark = pytest.mark.synthetic

POISON = "zxqpoison"


def _dash_reply(prompt):
    lines = re.findall(r"^(\d+)\|", prompt, re.MULTILINE)
    return LLMReply(
        text="\n".join(f"{i}|-" for i in lines),
        model="mock",
        provider="mock",
        usage=TokenUsage(total_tokens=10),
    )


class PoisonClient:
    """Fails 503 whenever the prompt contains the poison sentinel."""

    def __init__(self, token=POISON):
        self.token = token
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if self.token in prompt.lower():
            raise LLMError("synthetic poison", status=503)
        return _dash_reply(prompt)


class Always503:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        raise LLMError("synthetic outage", status=503)


class RecoverAfter:
    def __init__(self, fail_calls):
        self.fail_calls = fail_calls
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if self.calls <= self.fail_calls:
            raise LLMError("synthetic outage", status=503)
        return _dash_reply(prompt)


class SucceedsThenFails:
    """Succeeds until it sees the fail sentinel, then always 503."""

    def __init__(self, fail_token="zxqfail"):
        self.fail_token = fail_token
        self.calls = 0
        self.failed = False

    def complete(self, prompt):
        self.calls += 1
        if self.failed or self.fail_token in prompt.lower():
            self.failed = True
            raise LLMError("synthetic mid-pass failure", status=503)
        return _dash_reply(prompt)


def _store(tmp_path, specs, question_id="Q1"):
    """specs: list of (submission_id, answer)."""
    store = SqliteStore(str(tmp_path / "gapi.db"))
    apply_migrations(store.conn)
    for sid, answer in specs:
        store.enqueue(
            Submission(
                submission_id=sid,
                student_id="STU",
                question_id=question_id,
                answer=answer,
            )
        )
    return store


# 1. Full outage, rows 1,5,30,40,2000, concurrency 1 and 4, 10 passes
@pytest.mark.parametrize("n", [1, 5, 30, 40, 2000])
@pytest.mark.parametrize("concurrency", [1, 4])
def test_full_outage_rows_stay_pending(tmp_path, make_question, n, concurrency):
    q = make_question("text", question_id="Q1")
    ids = [f"S{i:05d}" for i in range(n)]
    store = _store(tmp_path, [(sid, f"answer {i}") for i, sid in enumerate(ids)])
    client = Always503()
    worker_mod.loop(
        store,
        {"Q1": q},
        lambda _q: client,
        model="mock",
        provider="mock",
        batch_size=20,
        concurrency=concurrency,
        breaker_fails=5,
        interval_s=1.0,
        outage_backoff_max_s=10.0,
        sleep=lambda s: None,
        iterations=10,
    )
    assert len(store.pending()) == n
    assert all(store.get_status(sid) != "review" for sid in ids)
    assert all(store.get_attempts(sid) == 0 for sid in ids)


# 2. Full outage, 50 questions x 5 rows: at most breaker_fails + concurrency + 2 calls
def test_full_outage_call_budget(tmp_path, make_question):
    questions = {}
    specs = []
    for qi in range(50):
        qid = f"Q{qi:02d}"
        questions[qid] = make_question("text", question_id=qid)
        for ri in range(5):
            specs.append((f"S{qi:02d}_{ri}", f"answer {qi}-{ri}"))
    store = SqliteStore(str(tmp_path / "gapi.db"))
    apply_migrations(store.conn)
    for sid, answer in specs:
        qid = sid.split("_")[0].replace("S", "Q")
        store.enqueue(
            Submission(
                submission_id=sid,
                student_id="STU",
                question_id=qid,
                answer=answer,
            )
        )
    client = Always503()
    stats = worker_mod.run_once(
        store,
        questions,
        lambda _q: client,
        model="mock",
        provider="mock",
        batch_size=20,
        concurrency=1,
        breaker_fails=5,
    )
    assert stats.outage is True
    assert client.calls <= 5 + 1 + 2, f"calls={client.calls}"


# 3. 100 poisoned rows in A1, 5 good rows in B2: good rows auto after <=2 passes
def test_poisoned_question_does_not_starve_other_question(tmp_path, make_question):
    q1 = make_question("text", question_id="A1")
    q2 = make_question("text", question_id="B2")
    specs = [(f"P{i:03d}", f"zxqpoison {i}") for i in range(100)]
    specs += [(f"G{i:03d}", f"good answer {i}") for i in range(5)]
    store = SqliteStore(str(tmp_path / "gapi.db"))
    apply_migrations(store.conn)
    for sid, answer in specs:
        store.enqueue(
            Submission(
                submission_id=sid,
                student_id="STU",
                question_id="A1" if sid.startswith("P") else "B2",
                answer=answer,
            )
        )
    client = PoisonClient()
    worker_mod.loop(
        store,
        {"A1": q1, "B2": q2},
        lambda _q: client,
        model="mock",
        provider="mock",
        batch_size=20,
        concurrency=1,
        breaker_fails=5,
        max_attempts=10,
        interval_s=1.0,
        outage_backoff_max_s=10.0,
        sleep=lambda s: None,
        iterations=2,
    )
    for i in range(5):
        sid = f"G{i:03d}"
        assert store.get_status(sid) == "auto", f"{sid} not auto"


# 4. 100 poisoned rows then 20 good rows in the SAME question: good rows graded
def test_poisoned_and_good_rows_same_question(tmp_path, make_question):
    q = make_question("text", question_id="A1")
    specs = [(f"P{i:03d}", f"zxqpoison {i}") for i in range(100)]
    specs += [(f"G{i:03d}", f"good answer {i}") for i in range(20)]
    store = _store(tmp_path, specs, question_id="A1")
    client = PoisonClient()
    worker_mod.run_once(
        store,
        {"A1": q},
        lambda _q: client,
        model="mock",
        provider="mock",
        batch_size=20,
        concurrency=1,
        breaker_fails=5,
        max_attempts=10,
    )
    for i in range(20):
        sid = f"G{i:03d}"
        assert store.get_status(sid) == "auto", f"{sid} not auto"


# 5. 100 poisoned rows + new good rows each pass -> attempts_exhausted after max_attempts
def test_poisoned_rows_exhaust_with_good_traffic(tmp_path, make_question):
    q1 = make_question("text", question_id="A1")
    q2 = make_question("text", question_id="B2")
    specs = [(f"P{i:03d}", f"zxqpoison {i}") for i in range(100)]
    store = SqliteStore(str(tmp_path / "gapi.db"))
    apply_migrations(store.conn)
    for sid, answer in specs:
        store.enqueue(
            Submission(
                submission_id=sid,
                student_id="STU",
                question_id="A1",
                answer=answer,
            )
        )
    client = PoisonClient()
    max_attempts = 3
    for pass_no in range(max_attempts):
        gid = f"G{pass_no:03d}"
        store.enqueue(
            Submission(
                submission_id=gid,
                student_id="STU",
                question_id="B2",
                answer=f"good answer pass {pass_no}",
            )
        )
        worker_mod.run_once(
            store,
            {"A1": q1, "B2": q2},
            lambda _q: client,
            model="mock",
            provider="mock",
            batch_size=20,
            concurrency=1,
            breaker_fails=5,
            max_attempts=max_attempts,
        )
    for i in range(100):
        sid = f"P{i:03d}"
        grade = store.get_grade(sid)
        assert grade is not None, f"{sid} has no grade"
        assert grade.status == "review"
        assert "attempts_exhausted" in grade.flags


# 6. Provider recovers after an outage: every row auto
def test_provider_recovers(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    ids = [f"S{i:03d}" for i in range(20)]
    store = _store(tmp_path, [(sid, f"answer {i}") for i, sid in enumerate(ids)])
    client = RecoverAfter(fail_calls=4)
    worker_mod.loop(
        store,
        {"Q1": q},
        lambda _q: client,
        model="mock",
        provider="mock",
        batch_size=20,
        concurrency=1,
        breaker_fails=5,
        interval_s=1.0,
        outage_backoff_max_s=10.0,
        sleep=lambda s: None,
        iterations=3,
    )
    assert len(store.pending()) == 0
    for sid in ids:
        assert store.get_status(sid) == "auto"


# 7. Mid-pass failure after successes: each affected row gains at most 1 attempt
def test_mid_pass_failure_bumps_at_most_once(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    good = [(f"G{i:03d}", f"good answer {i}") for i in range(20)]
    bad = [(f"B{i:03d}", f"zxqfail {i}") for i in range(20)]
    store = _store(tmp_path, good + bad, question_id="Q1")
    client = SucceedsThenFails()
    worker_mod.run_once(
        store,
        {"Q1": q},
        lambda _q: client,
        model="mock",
        provider="mock",
        batch_size=20,
        concurrency=1,
        breaker_fails=5,
    )
    for sid, _ in bad:
        attempts = store.get_attempts(sid)
        assert attempts <= 1, f"{sid} bumped {attempts} times in one pass"
