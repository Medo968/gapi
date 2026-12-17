"""G2 - fatal provider errors.

HTTP 401, 402 and 404 from OpenRouter are configuration errors: not retried,
not caught by the pipeline, and the CLI exits non-zero while keeping the
partial file. A 200 response body carrying an error object and no choices is
retried like a 5xx.

SYNTHETIC only (rule 9): httpx.MockTransport, no network, no spend.
"""

from __future__ import annotations

import json as _json
import sys
from pathlib import Path

import httpx
import pytest

import gapi.llm as llm
from gapi import cli
from gapi.cache import InMemoryCache
from gapi.llm import LLMFatalError, LLMError, LLMReply, parse_usage
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.schema import Submission

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]
QUESTION = ROOT / "samples" / "question_ar.json"
OR_MODEL = "deepseek/deepseek-v4.1-flash"


@pytest.fixture
def no_jitter(monkeypatch):
    monkeypatch.setattr(llm.random, "uniform", lambda a, b: 0.0)


def _ok(text="1|-"):
    return httpx.Response(
        200,
        json={
            "id": "gen-1",
            "model": OR_MODEL,
            "provider": "sail-research",
            "choices": [{"message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _client(handler, max_retries=4):
    sleeps = []
    requests = []

    def wrap(request):
        requests.append(request)
        return handler(request)

    c = llm.OpenRouterClient(
        api_key="sk-test", model=OR_MODEL, provider_only=("sail-research",),
        transport=httpx.MockTransport(wrap),
        sleep=lambda s: sleeps.append(s), max_retries=max_retries,
    )
    return c, sleeps, requests


def test_llm_fatal_error_subclasses_llm_error():
    assert issubclass(LLMFatalError, LLMError)


@pytest.mark.parametrize("status", [401, 402, 404])
def test_openrouter_fatal_status_not_retried(status):
    client, sleeps, requests = _client(
        lambda r, s=status: httpx.Response(s, text="nope")
    )
    with pytest.raises(LLMFatalError) as exc:
        client.complete("p")
    assert exc.value.status == status
    assert exc.value.attempts == 1
    assert len(requests) == 1
    assert sleeps == []


@pytest.mark.parametrize("status", [400, 403])
def test_openrouter_non_fatal_4xx_is_plain_llm_error(status):
    client, _, _ = _client(lambda r, s=status: httpx.Response(s, text="nope"))
    with pytest.raises(LLMError) as exc:
        client.complete("p")
    assert not isinstance(exc.value, LLMFatalError)
    assert exc.value.attempts == 1


def test_openrouter_error_body_on_200_is_retried(no_jitter):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(200, json={"error": {"message": "temporary"}})
        return _ok("1|R1")

    client, sleeps, requests = _client(handler)
    reply = client.complete("p")
    assert reply.text == "1|R1"
    assert len(requests) == 3
    assert sleeps == [1.0, 2.0]


def test_openrouter_error_body_on_200_exhausts_to_llm_error(no_jitter):
    client, _, requests = _client(
        lambda r: httpx.Response(200, json={"error": {"message": "boom"}}),
        max_retries=2,
    )
    with pytest.raises(LLMError) as exc:
        client.complete("p")
    assert not isinstance(exc.value, LLMFatalError)
    assert exc.value.attempts == 3
    assert len(requests) == 3


class _FatalClient:
    def complete(self, prompt):
        raise LLMFatalError("HTTP 401: bad key", status=401, attempts=1)


def test_pipeline_does_not_catch_llm_fatal_error(make_question):
    q = make_question("text")
    pipe = Pipeline(
        q, _FatalClient(), model="m", provider="openrouter",
        cache=InMemoryCache(),
        config=PipelineConfig(batch_size=20, allow_small=True),
    )
    subs = [Submission(submission_id="S1", student_id="STU-1",
                       question_id=q.question_id, answer="hello")]
    with pytest.raises(LLMFatalError):
        pipe.grade(subs)


def _write_answers(path, n):
    rows = [
        _json.dumps({"submission_id": f"S{i}", "student_id": f"STU-{i}",
                     "answer": f"unique answer number {i}"})
        for i in range(1, n + 1)
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


class _CliFatalClient:
    """First batch succeeds so on_grade writes the partial; second batch
    raises LLMFatalError."""

    def __init__(self, first_batch_size):
        self.first_batch_size = first_batch_size
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if self.calls == 1:
            lines = [f"{i}|R1" for i in range(1, self.first_batch_size + 1)]
            return LLMReply(text="\n".join(lines), model="m", provider="p",
                            usage=parse_usage({}))
        raise LLMFatalError("HTTP 401: invalid api key", status=401, attempts=1)


def test_cli_fatal_error_exits_nonzero_and_keeps_partial(tmp_path, monkeypatch):
    answers = tmp_path / "answers.jsonl"
    _write_answers(answers, 25)
    out = tmp_path / "out" / "grades.jsonl"
    partial = Path(str(out) + ".partial")

    def fake_make_client(args):
        return _CliFatalClient(first_batch_size=20), "m", "openrouter"

    monkeypatch.setattr(cli, "make_client", fake_make_client)

    rc = cli.main([
        "grade",
        "--question", str(QUESTION),
        "--answers", str(answers),
        "--out", str(out),
        "--provider", "openrouter",
        "--batch-size", "20",
    ])
    assert rc != 0, f"expected non-zero, got {rc}"
    assert partial.exists(), "partial file must be kept on fatal error"
    assert partial.read_text(encoding="utf-8").strip(), "partial must not be empty"


def test_run_eval_fatal_error_exits_nonzero(monkeypatch):
    import evals.run_eval as re_mod

    def fake_client(args):
        raise LLMFatalError("HTTP 401: bad key", status=401, attempts=1)

    monkeypatch.setattr(re_mod, "_client", fake_client)
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--injection-only"])

    rc = re_mod.main()
    assert rc != 0, f"expected non-zero, got {rc}"
