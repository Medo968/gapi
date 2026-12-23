"""N1 - replace the probe with a canary. SYNTHETIC."""
from __future__ import annotations

import re
import pytest

import gapi.worker as worker_mod
from gapi.cache import InMemoryCache
from gapi.hashing import question_cache_key
from gapi.llm import LLMError, LLMReply, TokenUsage
from gapi.normalize import normalize
from gapi.prompts import PROMPT_VERSION
from gapi.schema import Grade, Submission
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


class DieAfterFirstSuccess:
    """Succeeds on the first call, then raises 503 forever."""

    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if self.calls == 1:
            return _dash_reply(prompt)
        raise LLMError("synthetic mid-page outage", status=503)


def _new_store(tmp_path):
    store = SqliteStore(str(tmp_path / "gapi.db"))
    apply_migrations(store.conn)
    return store


# 1. A1 and B2 each have 100 poisoned rows at the head, C3 has 5 good rows:
#    C3 rows are auto after at most 2 passes.
@pytest.mark.parametrize("concurrency", [1, 4])
def test_two_poisoned_questions_do_not_starve_third(tmp_path, make_question, concurrency):
    qa = make_question("text", question_id="A1")
    qb = make_question("text", question_id="B2")
    qc = make_question("text", question_id="C3")
    store = _new_store(tmp_path)
    for i in range(100):
        store.enqueue(Submission(submission_id=f"PA{i:03d}", student_id="S", question_id="A1", answer=f"{POISON} a {i}"))
    for i in range(100):
        store.enqueue(Submission(submission_id=f"PB{i:03d}", student_id="S", question_id="B2", answer=f"{POISON} b {i}"))
    for i in range(5):
        store.enqueue(Submission(submission_id=f"GC{i:03d}", student_id="S", question_id="C3", answer=f"good c {i}"))

    client = PoisonClient()
    worker_mod.loop(
        store,
        {"A1": qa, "B2": qb, "C3": qc},
        lambda _q: client,
        model="mock",
        provider="mock",
        batch_size=20,
        concurrency=concurrency,
        breaker_fails=5,
        max_attempts=10,
        interval_s=1.0,
        outage_backoff_max_s=10.0,
        sleep=lambda _s: None,
        iterations=2,
    )
    for i in range(5):
        sid = f"GC{i:03d}"
        assert store.get_status(sid) == "auto", f"{sid} not auto"


# 2. Full outage, 100 rows in A1, and before each of 3 passes a new empty answer in B2:
#    no A1 row is review, attempts stay 0, outage=True.
@pytest.mark.parametrize("concurrency", [1, 4])
def test_full_outage_with_empty_answer_in_other_question(tmp_path, make_question, concurrency):
    qa = make_question("text", question_id="A1")
    qb = make_question("text", question_id="B2")
    store = _new_store(tmp_path)
    a_ids = [f"A{i:03d}" for i in range(100)]
    for i, sid in enumerate(a_ids):
        store.enqueue(Submission(submission_id=sid, student_id="S", question_id="A1", answer=f"answer {i}"))

    client = Always503()
    for p in range(3):
        store.enqueue(Submission(submission_id=f"E{p}", student_id="S", question_id="B2", answer=""))
        stats = worker_mod.run_once(
            store,
            {"A1": qa, "B2": qb},
            lambda _q: client,
            model="mock",
            provider="mock",
            batch_size=20,
            concurrency=concurrency,
            breaker_fails=5,
            max_attempts=3,
        )
        assert stats.outage is True, f"pass {p}: expected outage=True"

    assert all(store.get_status(sid) != "review" for sid in a_ids)
    assert all(store.get_attempts(sid) == 0 for sid in a_ids)


# 3. Same as 2, but the B2 answer is a cache hit instead of empty.
@pytest.mark.parametrize("concurrency", [1, 4])
def test_full_outage_with_cache_hit_in_other_question(tmp_path, make_question, concurrency):
    qa = make_question("text", question_id="A1")
    qb = make_question("text", question_id="B2")
    store = _new_store(tmp_path)
    a_ids = [f"A{i:03d}" for i in range(100)]
    for i, sid in enumerate(a_ids):
        store.enqueue(Submission(submission_id=sid, student_id="S", question_id="A1", answer=f"answer {i}"))

    cache = InMemoryCache()
    cached_text = "cached good answer"
    _grader, hash_form = normalize(cached_text, qb)
    ckey = question_cache_key(qb, hash_form, model="mock", provider="mock", prompt_version=PROMPT_VERSION)
    cache.put(
        ckey,
        hash_form,
        Grade(
            submission_id="SEED",
            item_ids=[],
            score=0.0,
            max_score=qb.max_score,
            reason="seeded",
            tier=2,
            status="auto",
            flags=[],
            model="mock",
            provider="mock",
            prompt_version=PROMPT_VERSION,
            rubric_version=qb.rubric_version,
        ),
    )

    client = Always503()
    for p in range(3):
        store.enqueue(Submission(submission_id=f"C{p}", student_id="S", question_id="B2", answer=cached_text))
        stats = worker_mod.run_once(
            store,
            {"A1": qa, "B2": qb},
            lambda _q: client,
            model="mock",
            provider="mock",
            batch_size=20,
            concurrency=concurrency,
            cache=cache,
            breaker_fails=5,
            max_attempts=3,
        )
        assert stats.outage is True, f"pass {p}: expected outage=True"

    assert all(store.get_status(sid) != "review" for sid in a_ids)
    assert all(store.get_attempts(sid) == 0 for sid in a_ids)


# 4. 2000 rows; the provider dies for good after its first successful call:
#    at most breaker_fails + concurrency + 2 further calls, then outage=True.
@pytest.mark.parametrize("concurrency", [1, 4])
def test_mid_page_outage_stops_within_call_budget(tmp_path, make_question, concurrency):
    q = make_question("text", question_id="Q1")
    store = _new_store(tmp_path)
    for i in range(2000):
        store.enqueue(Submission(submission_id=f"S{i:04d}", student_id="S", question_id="Q1", answer=f"unique answer {i}"))

    breaker_fails = 5
    client = DieAfterFirstSuccess()
    stats = worker_mod.run_once(
        store,
        {"Q1": q},
        lambda _q: client,
        model="mock",
        provider="mock",
        batch_size=20,
        concurrency=concurrency,
        breaker_fails=breaker_fails,
        max_attempts=3,
    )
    assert stats.outage is True
    # 1 initial success + at most breaker_fails + concurrency + 2 further calls
    max_calls = 1 + breaker_fails + concurrency + 2
    assert client.calls <= max_calls, f"calls={client.calls} > {max_calls}"
