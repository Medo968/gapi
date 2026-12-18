"""P2-19: sample questions carry subject so per-subject pooling in evals works."""

from __future__ import annotations

import pytest
from gapi.rubric import load_question

pytestmark = pytest.mark.synthetic


@pytest.mark.parametrize("path", ["samples/question_ar.json", "samples/question_en.json"])
def test_sample_question_has_subject(path):
    q = load_question(path)
    assert q.subject is not None and q.subject.strip()
    assert q.subject == "chemistry"
