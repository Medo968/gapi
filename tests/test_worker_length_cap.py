"""H2 - worker passes Settings.max_answer_chars into the pipeline.

SYNTHETIC only (rule 9).
"""
from __future__ import annotations

import pytest

from gapi.llm import MockClient
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore
from gapi.worker import run_once

pytestmark = pytest.mark.synthetic


def test_worker_too_long_is_saved_without_llm_call(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.enqueue(Submission(submission_id="S1", student_id="STU",
                             question_id=q.question_id, answer="x" * 5000))

    class Counting:
        def __init__(self):
            self.calls = 0
            self._inner = MockClient(mode="full")

        def complete(self, prompt):
            self.calls += 1
            return self._inner.complete(prompt)

    client = Counting()
    run_once(store, {q.question_id: q}, lambda _q: client,
             model="mock", provider="mock", max_answer_chars=10)
    g = store.get_grade("S1")
    assert g is not None
    assert g.status == "review" and "too_long" in g.flags
    assert client.calls == 0