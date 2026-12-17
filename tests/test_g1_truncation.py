"""G1 - truncated replies.

A truncated LLM reply (finish_reason == "length" for OpenRouter,
done_reason == "length" for Ollama) must never be accepted as a grade.

SYNTHETIC only (rule 9): httpx.MockTransport, no network, no spend.
"""

from __future__ import annotations

import httpx
import pytest

import gapi.llm as llm
from gapi.cache import InMemoryCache
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.schema import Submission

pytestmark = pytest.mark.synthetic

OR_MODEL = "deepseek/deepseek-v4.1-flash"


def _or_response(finish_reason):
    return httpx.Response(
        200,
        json={
            "id": "gen-1",
            "model": OR_MODEL,
            "provider": "sail-research",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "1|R1"},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        },
    )


def _ollama_response(done_reason):
    body = {
        "model": "test:latest",
        "message": {"role": "assistant", "content": "1|R1"},
        "done": True,
        "prompt_eval_count": 10,
        "eval_count": 1,
    }
    if done_reason is not None:
        body["done_reason"] = done_reason
    return httpx.Response(200, json=body)


# ---- LLMReply field ----

def test_llm_reply_truncated_defaults_to_false():
    r = llm.LLMReply(text="x", model="m", provider="p", usage=llm.TokenUsage())
    assert r.truncated is False


def test_llm_reply_accepts_truncated_flag():
    r = llm.LLMReply(text="x", model="m", provider="p",
                     usage=llm.TokenUsage(), truncated=True)
    assert r.truncated is True


# ---- OpenRouter finish_reason ----

def test_openrouter_length_finish_reason_sets_truncated():
    client = llm.OpenRouterClient(
        api_key="sk-test", model=OR_MODEL, provider_only=("sail-research",),
        transport=httpx.MockTransport(lambda r: _or_response("length")),
        sleep=lambda s: None,
    )
    assert client.complete("p").truncated is True


def test_openrouter_stop_finish_reason_is_not_truncated():
    client = llm.OpenRouterClient(
        api_key="sk-test", model=OR_MODEL, provider_only=("sail-research",),
        transport=httpx.MockTransport(lambda r: _or_response("stop")),
        sleep=lambda s: None,
    )
    assert client.complete("p").truncated is False


# ---- Ollama done_reason ----

def test_ollama_length_done_reason_sets_truncated():
    client = llm.OllamaClient(
        model="test:latest",
        transport=httpx.MockTransport(lambda r: _ollama_response("length")),
        sleep=lambda s: None,
    )
    assert client.complete("p").truncated is True


def test_ollama_stop_done_reason_is_not_truncated():
    client = llm.OllamaClient(
        model="test:latest",
        transport=httpx.MockTransport(lambda r: _ollama_response("stop")),
        sleep=lambda s: None,
    )
    assert client.complete("p").truncated is False


# ---- Pipeline: truncated reply handling ----

class _TruncatedClient:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return llm.LLMReply(
            text="1|R1", model="m", provider="p",
            usage=llm.parse_usage({}), truncated=True,
        )


def test_truncated_reply_retried_then_review_and_never_cached(make_question):
    q = make_question("text")
    client = _TruncatedClient()
    pipe = Pipeline(
        q, client, model="m", provider="p",
        cache=InMemoryCache(),
        config=PipelineConfig(batch_size=20, allow_small=True),
    )
    subs = [
        Submission(submission_id=f"S{i}", student_id=f"STU-{i}",
                   question_id=q.question_id, answer=f"answer{i}")
        for i in range(1, 4)
    ]
    grades = pipe.grade(subs)
    assert client.calls == 2, f"expected 2 calls (attempt + 1 retry), got {client.calls}"
    assert all(g.status == "review" for g in grades)
    assert all("truncated" in g.flags for g in grades)

    # Not cached: a second run with the same submissions must hit the client again.
    grades2 = pipe.grade(subs)
    assert client.calls == 4, f"expected cache miss on second run, got calls={client.calls}"
    assert all(g.status == "review" for g in grades2)


class _TruncatedThenGoodClient:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        if self.calls == 1:
            return llm.LLMReply(
                text="1|R1", model="m", provider="p",
                usage=llm.parse_usage({}), truncated=True,
            )
        return llm.LLMReply(
            text="\n".join(f"{i}|R1,R2" for i in range(1, 4)),
            model="m", provider="p", usage=llm.parse_usage({}),
        )


def test_truncated_first_attempt_good_retry_is_auto_with_retried_flag(make_question):
    q = make_question("text")
    client = _TruncatedThenGoodClient()
    pipe = Pipeline(
        q, client, model="m", provider="p",
        cache=InMemoryCache(),
        config=PipelineConfig(batch_size=20, allow_small=True),
    )
    subs = [
        Submission(submission_id=f"S{i}", student_id=f"STU-{i}",
                   question_id=q.question_id, answer=f"answer{i}")
        for i in range(1, 4)
    ]
    grades = pipe.grade(subs)
    assert client.calls == 2
    assert all(g.status == "auto" for g in grades), [g.status for g in grades]
    assert all(g.tier == 2 for g in grades), [g.tier for g in grades]
    assert all("retried" in g.flags for g in grades)
    assert all("truncated" not in g.flags for g in grades)
