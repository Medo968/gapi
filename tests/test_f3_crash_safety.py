"""F3 - crash safety: bad HTTP 200 and partial file on crash.

SYNTHETIC only (rule 9): httpx.MockTransport, no network, no spend.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from gapi import cli, llm
from gapi.cache import InMemoryCache
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.rubric import load_question
from gapi.schema import Submission

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]
QUESTION = ROOT / "samples" / "question_ar.json"


def _answers(tmp_path, n=2):
    path = tmp_path / "answers.jsonl"
    rows = [
        json.dumps({"submission_id": f"S{i}", "student_id": f"STU-{i}", "answer": f"answer {i}"})
        for i in range(1, n + 1)
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _load():
    return load_question(str(QUESTION))


def test_html_200_routes_to_review_with_llm_error():
    question = _load()

    def handler(request):
        return httpx.Response(
            200, text="<html>server error</html>",
            headers={"content-type": "text/html"},
        )

    client = llm.OpenRouterClient(
        api_key="sk-test",
        model="test-model",
        provider_only=("sail-research",),
        transport=httpx.MockTransport(handler),
        sleep=lambda s: None,
        max_retries=2,
    )
    subs = [
        Submission(
            submission_id="S1", student_id="STU-1",
            question_id=question.question_id, answer="some answer",
        )
    ]
    pipe = Pipeline(
        question, client, model="test-model", provider="openrouter",
        cache=InMemoryCache(),
        config=PipelineConfig(batch_size=20, allow_small=True),
    )
    grades = pipe.grade(subs)  # must NOT raise
    assert len(grades) == 1
    assert grades[0].status == "review"
    assert "llm_error" in grades[0].flags


def test_partial_file_on_crash(tmp_path):
    question = _load()

    class FlakyClient:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt):
            self.calls += 1
            if self.calls <= 2:
                return llm.LLMReply(
                    text="1|R1", model="m", provider="p", usage=llm.parse_usage({}),
                )
            raise RuntimeError("simulated crash on later batch")

    subs = [
        Submission(
            submission_id=f"S{i}", student_id=f"STU-{i}",
            question_id=question.question_id, answer=f"answer {i}",
        )
        for i in range(1, 4)
    ]
    pipe = Pipeline(
        question, FlakyClient(), model="m", provider="p",
        cache=InMemoryCache(),
        config=PipelineConfig(batch_size=1, allow_small=True),
    )

    emitted = []
    partial = tmp_path / "out" / "grades.jsonl.partial"

    def on_grade(g):
        emitted.append(g)
        partial.parent.mkdir(parents=True, exist_ok=True)
        with open(partial, "a", encoding="utf-8") as f:
            f.write(g.model_dump_json() + "\n")

    with pytest.raises(RuntimeError, match="simulated crash"):
        pipe.grade(subs, on_grade=on_grade)

    assert len(emitted) == 2, "first two batches should have completed"
    assert partial.exists(), "partial file should exist after crash"
    lines = partial.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_on_grade_fires_for_zero_duplicates_and_cache():
    question = _load()

    class SimpleClient:
        def complete(self, prompt):
            return llm.LLMReply(
                text="1|R1", model="m", provider="p", usage=llm.parse_usage({}),
            )

    subs = [
        Submission(submission_id="S1", student_id="A", question_id=question.question_id, answer=""),
        Submission(submission_id="S2", student_id="B", question_id=question.question_id, answer="hello"),
        Submission(submission_id="S3", student_id="C", question_id=question.question_id, answer="hello"),
    ]
    pipe = Pipeline(
        question, SimpleClient(), model="m", provider="p",
        cache=InMemoryCache(),
        config=PipelineConfig(batch_size=20, allow_small=True),
    )
    emitted = []
    grades = pipe.grade(subs, on_grade=emitted.append)
    assert len(grades) == 3
    assert len(emitted) == 3, "on_grade must fire once per submission incl zero+duplicates"
    assert sorted(g.submission_id for g in emitted) == ["S1", "S2", "S3"]

    emitted2 = []
    sub4 = Submission(submission_id="S4", student_id="D", question_id=question.question_id, answer="hello")
    grades2 = pipe.grade([sub4], on_grade=emitted2.append)
    assert len(grades2) == 1
    assert len(emitted2) == 1, "cache hit must fire on_grade"
    assert "cache_hit" in emitted2[0].flags


def test_cli_deletes_partial_on_success(tmp_path):
    answers = _answers(tmp_path, n=3)
    out = tmp_path / "out" / "grades.jsonl"
    result = cli.main([
        "grade",
        "--question", str(QUESTION),
        "--answers", str(answers),
        "--out", str(out),
        "--provider", "mock",
    ])
    assert result == 0
    assert out.exists()
    assert not Path(str(out) + ".partial").exists(), "partial must be deleted on success"
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
