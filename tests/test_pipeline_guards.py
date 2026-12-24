"""H2 - pipeline length guard and batch isolation on 400/413/422.

SYNTHETIC plumbing tests only (rule 9). No live calls, no real student data.
"""
from __future__ import annotations

import math
import re

import pytest

from gapi.cache import InMemoryCache
from gapi.llm import LLMError, LLMFatalError, LLMReply, TokenUsage
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.schema import Submission

pytestmark = pytest.mark.synthetic

QID = "SYNTHETIC-Q1"
_ANSWER_LINE = re.compile(r"^(\d+)\|<ans_[a-z0-9_]+>", re.MULTILINE)


def _subs(n, answer_fn=None):
    return [
        Submission(submission_id=f"S{i}", student_id=f"STU-SECRET-{i}",
                   question_id=QID,
                   answer=(answer_fn(i) if answer_fn else f"answer {i}"))
        for i in range(1, n + 1)
    ]


def _full(prompt):
    n = len(_ANSWER_LINE.findall(prompt))
    return "\n".join(f"{i}|R1,R2" for i in range(1, n + 1))


def _pipe(q, client, **kw):
    return Pipeline(q, client, model="mock", provider="mock", **kw)


class SizeRejectClient:
    """Awards every item, but raises LLMError(status=400) when the prompt is
    larger than limit characters. Counts every call and every success."""

    def __init__(self, limit=200_000):
        self.limit = limit
        self.calls = 0
        self.successes = 0
        self.prompts = []

    def complete(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        if len(prompt) > self.limit:
            raise LLMError("prompt too large", status=400)
        self.successes += 1
        return LLMReply(text=_full(prompt), model="mock", provider="mock", usage=TokenUsage())


class Always500:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        raise LLMError("provider down", status=500)


class FatalClient:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        raise LLMFatalError("bad key", status=401)


def test_max_answer_chars_default_none():
    assert PipelineConfig().max_answer_chars is None


def test_bisects_400_to_isolate_one_bad_answer(make_question):
    client = SizeRejectClient()
    p = _pipe(make_question("text"), client, config=PipelineConfig(batch_size=20))
    subs = _subs(19)
    subs.append(Submission(submission_id="S20", student_id="STU-SECRET-20",
                           question_id=QID, answer="B" * 1_000_000))
    grades = p.grade(subs)
    assert len(grades) == 20
    assert sum(g.status == "auto" for g in grades) == 19
    big = grades[-1]
    assert big.status == "review" and big.tier == 3
    assert "rejected_by_provider" in big.flags
    assert "llm_error" not in big.flags
    assert client.calls <= 2 * math.log2(20) + 3
    assert p.retry_calls == 0
    assert p.calls == client.successes


def test_oversized_answer_is_too_long_and_never_sent(make_question):
    client = SizeRejectClient()
    cfg = PipelineConfig(batch_size=20, max_answer_chars=8000)
    p = _pipe(make_question("text"), client, config=cfg)
    subs = _subs(19)
    subs.append(Submission(submission_id="S20", student_id="STU-SECRET-20",
                           question_id=QID, answer="B" * 1_000_000))
    grades = p.grade(subs)
    big = grades[-1]
    assert big.status == "review" and big.tier == 3
    assert "too_long" in big.flags
    assert big.item_ids == [] and big.score == 0.0
    assert sum(g.status == "auto" for g in grades) == 19
    assert all("b" * 1000 not in pr.lower() for pr in client.prompts)
    assert client.calls == 1


def test_too_long_fires_on_grade(make_question):
    client = SizeRejectClient()
    cfg = PipelineConfig(batch_size=20, max_answer_chars=8000)
    p = _pipe(make_question("text"), client, config=cfg)
    seen = []
    subs = _subs(19)
    subs.append(Submission(submission_id="S20", student_id="STU-SECRET-20",
                           question_id=QID, answer="B" * 1_000_000))
    p.grade(subs, on_grade=seen.append)
    big = [g for g in seen if g.submission_id == "S20"]
    assert len(big) == 1
    assert "too_long" in big[0].flags


def test_too_long_never_cached(make_question):
    q = make_question("text")
    cache = InMemoryCache()
    cfg = PipelineConfig(batch_size=20, max_answer_chars=8000)
    subs = _subs(19)
    subs.append(Submission(submission_id="S20", student_id="STU-SECRET-20",
                           question_id=QID, answer="B" * 1_000_000))
    p1 = _pipe(q, SizeRejectClient(), cache=cache, config=cfg)
    p1.grade(subs)
    c2 = SizeRejectClient()
    p2 = _pipe(q, c2, cache=cache, config=cfg)
    big2 = p2.grade(subs)[-1]
    assert "too_long" in big2.flags
    assert "cache_hit" not in big2.flags
    assert big2.tier == 3
    assert c2.calls == 0


def test_5xx_exhaustion_marks_whole_batch_llm_error_no_bisection(make_question):
    client = Always500()
    p = _pipe(make_question("text"), client, config=PipelineConfig(batch_size=20))
    grades = p.grade(_subs(20))
    assert client.calls == 2
    assert p.retry_calls == 1
    assert p.calls == 0
    assert all(g.status == "review" and g.tier == 3 for g in grades)
    assert all("llm_error" in g.flags and "retry_exhausted" in g.flags for g in grades)
    assert all("rejected_by_provider" not in g.flags for g in grades)


def test_fatal_error_propagates_without_bisection(make_question):
    client = FatalClient()
    p = _pipe(make_question("text"), client, config=PipelineConfig(batch_size=20))
    with pytest.raises(LLMFatalError):
        p.grade(_subs(20))
    assert client.calls == 1