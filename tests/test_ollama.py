"""T7 amendment — Ollama provider (offline half).

All calls go through httpx.MockTransport; no socket is opened.
Written before the implementation. SYNTHETIC plumbing data only (rule 6).
"""

from __future__ import annotations

import json

import httpx
import pytest

import gapi.llm as llm
from gapi.llm import LLMClient, LLMError, OllamaClient, parse_ollama_usage
from gapi.hashing import question_cache_key
from gapi.normalize import normalize
from gapi.parser import parse_reply
from gapi.prompts import build_payload

pytestmark = pytest.mark.synthetic

MODEL = "local-test-model"


def _ok(text="1|-", thinking="", model=MODEL):
    message = {"role": "assistant", "content": text}
    if thinking:
        message["thinking"] = thinking
    return httpx.Response(
        200,
        json={
            "model": model,
            "message": message,
            "done": True,
            "prompt_eval_count": 120,
            "eval_count": 7,
        },
    )


def _make(handler, max_retries=2, **kw):
    sleeps: list[float] = []
    requests: list[httpx.Request] = []

    def wrap(request):
        requests.append(request)
        return handler(request)

    client = OllamaClient(
        model=MODEL,
        transport=httpx.MockTransport(wrap),
        sleep=lambda s: sleeps.append(s),
        max_retries=max_retries,
        **kw,
    )
    return client, sleeps, requests


@pytest.fixture
def no_jitter(monkeypatch):
    monkeypatch.setattr(llm.random, "uniform", lambda a, b: 0.0)


def test_ollama_satisfies_the_protocol():
    client, _, _ = _make(lambda r: _ok())
    assert isinstance(client, LLMClient)


def test_model_name_is_required():
    with pytest.raises(ValueError, match="model"):
        OllamaClient(model="")


def test_request_body_sets_temperature_and_disables_thinking(no_jitter):
    client, _, requests = _make(lambda r: _ok())
    client.complete("the prompt")
    body = json.loads(requests[0].read())
    assert body["model"] == MODEL
    assert body["stream"] is False
    assert body["messages"] == [{"role": "user", "content": "the prompt"}]
    assert body["options"]["temperature"] == 0
    assert body["think"] is False


def test_context_window_is_explicit_and_generous(no_jitter):
    """Silent truncation of the rubric prefix would produce confident wrong grades."""
    client, _, requests = _make(lambda r: _ok())
    assert client.num_ctx >= 8192
    client.complete("p")
    assert json.loads(requests[0].read())["options"]["num_ctx"] == client.num_ctx


def test_no_authorization_header_is_sent(no_jitter):
    client, _, requests = _make(lambda r: _ok())
    client.complete("p")
    assert "authorization" not in requests[0].headers


def test_usage_maps_ollama_counters():
    usage = parse_ollama_usage({"prompt_eval_count": 120, "eval_count": 7})
    assert usage.prompt_tokens == 120
    assert usage.completion_tokens == 7
    assert usage.total_tokens == 127
    assert usage.cached_prompt_tokens == 0


def test_provider_is_labelled_ollama(no_jitter):
    client, _, _ = _make(lambda r: _ok())
    reply = client.complete("p")
    assert reply.provider == "ollama"
    assert reply.model == MODEL


def test_thinking_text_is_surfaced_and_warned(no_jitter, caplog):
    client, _, _ = _make(lambda r: _ok(thinking="let me consider..."))
    with caplog.at_level("WARNING", logger="gapi.llm"):
        reply = client.complete("p")
    assert reply.thinking == "let me consider..."
    assert any("thinking" in r.message for r in caplog.records)


def test_model_that_rejects_think_is_retried_without_it(no_jitter):
    def handler(request):
        body = json.loads(request.read())
        if "think" in body:
            return httpx.Response(400, text='{"error":"model does not support thinking"}')
        return _ok()

    client, sleeps, requests = _make(handler)
    reply = client.complete("p")
    assert reply.text == "1|-"
    assert len(requests) == 2
    assert sleeps == [], "dropping an unsupported field is not a backoff retry"
    assert "think" not in json.loads(requests[1].read())


def test_503_is_retried_with_backoff(no_jitter):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return _ok() if calls["n"] >= 2 else httpx.Response(503)

    client, sleeps, requests = _make(handler)
    client.complete("p")
    assert len(requests) == 2
    assert sleeps == [1.0]


def test_connection_refused_gives_an_actionable_error(no_jitter):
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    client, _, _ = _make(handler, max_retries=1)
    with pytest.raises(LLMError, match="Is Ollama running"):
        client.complete("p")


def test_malformed_response_raises(no_jitter):
    client, _, _ = _make(lambda r: httpx.Response(200, json={"done": True}))
    with pytest.raises(LLMError, match="malformed"):
        client.complete("p")


def test_round_trip_prompt_parse_score(make_question):
    q = make_question("text")
    answers = [normalize(a, q)[0] for a in ("first", "second")]
    payload = build_payload(q, answers)
    client, _, _ = _make(lambda r: _ok(text="1|R1\n2|-"))
    parsed = parse_reply(client.complete(payload).text, q, 2)
    assert parsed.retry == ()
    assert parsed.items == {1: ("R1",), 2: ()}


def test_ollama_and_openrouter_never_share_a_cache_row(make_question):
    q = make_question("text")
    _, hf = normalize("same answer", q)
    a = question_cache_key(q, hf, model=MODEL, provider="ollama", prompt_version="p1")
    b = question_cache_key(q, hf, model=MODEL, provider="together", prompt_version="p1")
    assert a != b


def test_default_ollama_model_is_medo_fast():
    from gapi.llm import DEFAULT_OLLAMA_MODEL

    assert DEFAULT_OLLAMA_MODEL == "medo-fast:latest"


INSTALLED = ["medo-deep:latest", "medo-fast:latest", "deepseek-v4.1-flash:cloud"]


@pytest.mark.parametrize(
    "requested,expected",
    [
        ("medo-fast", "medo-fast:latest"),
        ("medo-fast:latest", "medo-fast:latest"),
        ("medo-deep", "medo-deep:latest"),
    ],
)
def test_bare_model_name_resolves_to_latest(requested, expected):
    from gapi.llm import resolve_model_name

    assert resolve_model_name(requested, INSTALLED) == expected


def test_bare_name_never_resolves_to_a_cloud_tag():
    from gapi.llm import resolve_model_name

    assert resolve_model_name("deepseek-v4.1-flash", ["deepseek-v4.1-flash:cloud"]) is None
    assert (
        resolve_model_name("deepseek-v4.1-flash:cloud", INSTALLED)
        == "deepseek-v4.1-flash:cloud"
    )


def test_unknown_model_resolves_to_none():
    from gapi.llm import resolve_model_name

    assert resolve_model_name("nope", INSTALLED) is None


def test_cloud_model_warns_that_prompts_leave_the_machine(caplog):
    with caplog.at_level("WARNING", logger="gapi.llm"):
        OllamaClient(model="deepseek-v4.1-flash:cloud")
    assert any("LEAVE this machine" in r.message for r in caplog.records)