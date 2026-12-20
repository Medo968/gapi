"""J1 - merge-damage repairs: single token accounting, intact store protocol,
no stray module-level code. SYNTHETIC."""
from __future__ import annotations

import pytest

import gapi.store as store_mod
from gapi.budget import Budget
from gapi.llm import LLMReply, TokenUsage
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore, SubmissionStore

pytestmark = pytest.mark.synthetic


class _OneCallClient:
    """One valid dash reply reporting exactly 100 total tokens."""

    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return LLMReply(
            text="1|-",
            model="mock",
            provider="mock",
            usage=TokenUsage(prompt_tokens=60, completion_tokens=40, total_tokens=100),
        )


def test_usage_recorded_once(make_question):
    q = make_question()
    client = _OneCallClient()
    budget = Budget(cap=10000)
    pipe = Pipeline(q, client, model="mock", provider="mock",
                    config=PipelineConfig(batch_size=20, allow_small=True),
                    budget=budget)
    sub = Submission(submission_id="S1", student_id="STU",
                     question_id=q.question_id, answer="synthetic answer one")
    grades = pipe.grade([sub])
    assert len(grades) == 1
    assert client.calls == 1
    assert budget.used == 100, f"tokens counted twice: used={budget.used}"


def test_submission_store_protocol_declares_ping():
    assert isinstance(InMemorySubmissionStore(), SubmissionStore)
    assert hasattr(SubmissionStore, "ping"), "SubmissionStore protocol must declare ping"


def test_no_module_level_enqueue_batch():
    assert not hasattr(store_mod, "enqueue_batch"), (
        "stray module-level enqueue_batch swallowed the protocol body"
    )