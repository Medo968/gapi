"""H5c - Pipeline budget cap + worker exit 5. SYNTHETIC."""
from __future__ import annotations

import json
import time

import pytest

from gapi.budget import Budget, BudgetExceeded
from gapi.llm import LLMReply, MockClient, TokenUsage
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.schema import Question
from gapi.store import InMemorySubmissionStore
from gapi.tenant_auth import sign  # noqa

pytestmark = pytest.mark.synthetic


class _CountingClient:
    """Returns a fixed reply, records how many complete() calls happened."""

    def __init__(self, tokens_per_call=100, reply_text='{"item_ids": ["R1"]}'):
        self.tokens_per_call = tokens_per_call
        self.reply_text = reply_text
        self.calls = 0

    def complete(self, prompt, *, model=None, provider=None, **kw):
        self.calls += 1
        return LLMReply(
            text=self.reply_text,
            model="mock",
            provider="mock",
            usage=TokenUsage(total_tokens=self.tokens_per_call),
        )


def _sub(sid, answer="ans"):
    from gapi.schema import Submission as S
    return S(submission_id=sid, student_id="S", question_id="SYNTHETIC-Q1", answer=answer)


def test_pipeline_raises_budget_exceeded(make_question):
    q = make_question()
    client = _CountingClient(tokens_per_call=100, reply_text="1|-")
    budget = Budget(cap=150)  # two calls fit; the third prepare must raise
    pipe = Pipeline(q, client, model="mock", provider="mock",
                    config=PipelineConfig(batch_size=1, allow_small=True),
                    budget=budget)
    subs = [_sub("1", "alpha"), _sub("2", "beta"), _sub("3", "gamma")]
    with pytest.raises(BudgetExceeded):
        pipe.grade(subs)


def test_pipeline_under_cap_completes(make_question):
    q = make_question()
    client = _CountingClient(tokens_per_call=100)
    budget = Budget(cap=10000)
    pipe = Pipeline(q, client, model="mock", provider="mock",
                    config=PipelineConfig(batch_size=20, allow_small=True),
                    budget=budget)
    subs = [_sub("1")]
    grades = pipe.grade(subs)
    assert len(grades) == 1
    assert budget.used >= 100


def test_budget_exceeded_leaves_rows_pending(make_question):
    """on_grade gets called for graded rows; if BudgetExceeded raised,
    ungraded rows stay pending."""
    from gapi.store import InMemorySubmissionStore
    store = InMemorySubmissionStore()
    for i in range(3):
        store.enqueue(_sub(str(i)))

    class _FailSecond(_CountingClient):
        def complete(self, prompt, *, model=None, provider=None, **kw):
            self.calls += 1
            if self.calls == 2:
                raise BudgetExceeded("cap reached")
            return LLMReply(text='{"item_ids": ["R1"]}', model="mock",
                            provider="mock",
                            usage=TokenUsage(total_tokens=100))

    q = make_question()
    client = _FailSecond()
    pipe = Pipeline(q, client, model="mock", provider="mock",
                    config=PipelineConfig(batch_size=20, allow_small=True),
                    budget=Budget(cap=150))
    with pytest.raises(BudgetExceeded):
        pipe.grade(store.pending(), on_grade=store.save_grade)
    # At least one row saved, at least one pending
    pending = store.pending()
    assert len(pending) >= 1, "some rows must stay pending"


def test_worker_main_exits_5_on_budget_exceeded(tmp_path, make_question, monkeypatch):
    """worker.main returns 5 when Pipeline raises BudgetExceeded."""
    from gapi import worker as worker_mod
    qd = make_question().model_dump()
    qfile = tmp_path / "q.json"
    qfile.write_text(json.dumps(qd))

    store = InMemorySubmissionStore()
    for i in range(20):
        store.enqueue(_sub(str(i)))
    monkeypatch.setattr(worker_mod, "open_store", lambda _p: store)

    class _Boom:
        def complete(self, prompt, **kw):
            raise BudgetExceeded("cap")
    monkeypatch.setattr(worker_mod, "build_client", lambda _s, gate=None: _Boom())

    rc = worker_mod.main(
        ["--questions", str(qfile), "--once"],
        env={
            "GAPI_STORE_PATH": str(tmp_path / "w.db"),
            "GAPI_PROVIDER": "mock",
            "GAPI_RUN_TOKEN_CAP": "1",
        },
    )
    assert rc == 5