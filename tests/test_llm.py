"""T7 — LLM clients (offline half).

MockClient and OpenRouterClient are exercised through httpx.MockTransport, so no
socket is opened; the conftest guard enforces that. The live smoke test is a
separate script, evals/smoke_t7.py, run by a human with a key.

Written before the implementation. SYNTHETIC plumbing data only (rule 6).
"""

from __future__ import annotations

import httpx
import pytest

import gapi.llm as llm
from gapi.llm import (
    LLMClient,
    LLMError,
    LLMReply,
    MockClient,
    OpenRouterClient,
    TokenUsage,
    parse_usage,
    validate_no_reasoning,
)
from gapi.normalize import normalize
from gapi.parser import parse_reply
from gapi.prompts import build_payload
from gapi.scoring import score_answer

pytestmark = pytest.mark.synthetic

MODEL = "deepseek/deepseek-v4.1-flash"


def _ok(text="1|-", provider="Together", usage=None):
    return httpx.Response(
        200,
        json={
            "id": "gen-1",
            "model": MODEL,
            "provider": provider,
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": usage
            or {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "total_tokens": 105,
                "completion_tokens_details": {"reasoning_tokens": 0},
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        },
    )


def _make(handler, max_retries=4):
    sleeps: list[float] = []
    requests: list[httpx.Request] = []

    def wrap(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = OpenRouterClient(
        api_key="sk-test",
        model=MODEL,
        provider_only=("sail-research",),
        transport=httpx.MockTransport(wrap),
        sleep=lambda s: sleeps.append(s),
        max_retries=max_retries,
    )
    return client, sleeps, requests


@pytest.fixture
def no_jitter(monkeypatch):
    monkeypatch.setattr(llm.random, "uniform", lambda a, b: 0.0)


# ------------------------------------------------------------------ protocol --
def test_mock_client_satisfies_the_protocol():
    assert isinstance(MockClient(), LLMClient)


def test_openrouter_client_satisfies_the_protocol():
    client, _, _ = _make(lambda r: _ok())
    assert isinstance(client, LLMClient)


# ------------------------------------------------------------------ mock -----
def test_dash_mode_produces_a_parseable_all_zero_reply(make_question):
    q = make_question("text")
    payload = build_payload(q, ["first", "second"])
    reply = MockClient(mode="dash").complete(payload)
    parsed = parse_reply(reply.text, q, 2)
    assert parsed.dirty is False
    assert parsed.items == {1: (), 2: ()}
    assert parsed.retry == ()


def test_full_mode_awards_every_rubric_item(make_question):
    q = make_question("text")
    payload = build_payload(q, ["first", "second"])
    reply = MockClient(mode="full").complete(payload)
    parsed = parse_reply(reply.text, q, 2)
    assert parsed.items == {1: ("R1", "R2"), 2: ("R1", "R2")}


def test_custom_responder_is_used():
    client = MockClient(responder=lambda prompt: "1|R1")
    assert client.complete("anything").text == "1|R1"


def test_mock_reply_shape():
    reply = MockClient().complete("1|" + "\u27e6" + "x" + "\u27e7")
    assert reply.model == "mock"
    assert reply.provider == "mock"
    assert reply.usage.reasoning_tokens == 0


def test_bad_mock_mode_is_rejected():
    with pytest.raises(ValueError):
        MockClient(mode="generous")


# -------------------------------------------------------- request construction --
def test_request_body_pins_provider_and_settings(no_jitter):
    client, _, requests = _make(lambda r: _ok())
    client.complete("the prompt")
    body = requests[0].read()
    import json as _json

    data = _json.loads(body)
    assert data["model"] == MODEL
    assert data["temperature"] == 0
    assert data["messages"] == [{"role": "user", "content": "the prompt"}]
    assert data["provider"] == {
        "only": ["sail-research"],
        "allow_fallbacks": False,
        "data_collection": "deny",
    }


def test_reasoning_is_disabled_in_the_request_body(no_jitter):
    client, _, requests = _make(lambda r: _ok())
    client.complete("p")
    import json as _json

    data = _json.loads(requests[0].read())
    assert data["reasoning"]["enabled"] is False


def test_authorization_header_uses_bearer(no_jitter):
    client, _, requests = _make(lambda r: _ok())
    client.complete("p")
    assert requests[0].headers["authorization"] == "Bearer sk-test"


def test_api_key_is_required():
    with pytest.raises(ValueError, match="key"):
        OpenRouterClient(api_key="", model=MODEL, provider_only=("sail-research",))


# --------------------------------------------------------------------- usage --
def test_usage_parsed_from_standard_shape():
    usage = parse_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "completion_tokens_details": {"reasoning_tokens": 0},
            "prompt_tokens_details": {"cached_tokens": 42},
        }
    )
    assert usage.cached_prompt_tokens == 42
    assert usage.reasoning_tokens == 0


def test_usage_parsed_from_alternate_keys():
    usage = parse_usage(
        {"prompt_tokens": 9, "completion_tokens": 3, "prompt_tokens_cached": 7, "reasoning_tokens": 0}
    )
    assert usage.cached_prompt_tokens == 7


def test_usage_is_logged(no_jitter, caplog):
    client, _, _ = _make(lambda r: _ok())
    with caplog.at_level("INFO", logger="gapi.llm"):
        client.complete("p")
    assert any("usage" in record.message for record in caplog.records)


def test_validate_no_reasoning():
    validate_no_reasoning(TokenUsage(reasoning_tokens=0))
    with pytest.raises(LLMError, match="reasoning"):
        validate_no_reasoning(TokenUsage(reasoning_tokens=12))


def test_missing_usage_defaults_to_zero(no_jitter):
    client, _, _ = _make(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "1|-"}}]}))
    assert client.complete("p").usage == TokenUsage()


# ------------------------------------------------------------------- retries --
def test_success_on_first_try_never_sleeps(no_jitter):
    client, sleeps, requests = _make(lambda r: _ok())
    client.complete("p")
    assert len(requests) == 1
    assert sleeps == []


def test_429_then_success(no_jitter):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return _ok() if calls["n"] >= 3 else httpx.Response(429)

    client, sleeps, requests = _make(handler)
    reply = client.complete("p")
    assert reply.text == "1|-"
    assert len(requests) == 3
    assert sleeps == [1.0, 2.0], "exponential backoff with base 1s, jitter pinned to 0"


def test_5xx_then_success(no_jitter):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)
        if calls["n"] == 2:
            return httpx.Response(502)
        return _ok()

    client, sleeps, requests = _make(handler)
    client.complete("p")
    assert len(requests) == 3
    assert sleeps == [1.0, 2.0]


def test_retry_after_header_floors_the_delay(no_jitter):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "5"})
        return _ok()

    client, sleeps, _ = _make(handler)
    client.complete("p")
    assert sleeps[0] == 5.0


def test_400_is_not_retried(no_jitter):
    client, sleeps, requests = _make(lambda r: httpx.Response(400, text="bad request"))
    with pytest.raises(LLMError) as exc:
        client.complete("p")
    assert exc.value.status == 400
    assert exc.value.attempts == 1
    assert len(requests) == 1
    assert sleeps == []


def test_exhaustion_raises_after_max_attempts(no_jitter):
    client, sleeps, requests = _make(lambda r: httpx.Response(500), max_retries=2)
    with pytest.raises(LLMError) as exc:
        client.complete("p")
    assert exc.value.status == 500
    assert exc.value.attempts == 3
    assert len(requests) == 3
    assert sleeps == [1.0, 2.0]


def test_timeout_is_retried_then_raises(no_jitter):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    client, sleeps, requests = _make(handler, max_retries=1)
    with pytest.raises(LLMError, match="transport"):
        client.complete("p")
    assert len(requests) == 2
    assert sleeps == [1.0]


def test_malformed_response_raises(no_jitter):
    client, _, _ = _make(lambda r: httpx.Response(200, json={"choices": []}))
    with pytest.raises(LLMError, match="malformed"):
        client.complete("p")


# --------------------------------------------------------------- integration --
def test_mock_round_trip_prompt_to_score(make_question):
    q = make_question("text")
    answers = [normalize(a, q)[0] for a in ("first", "second")]
    payload = build_payload(q, answers)
    parsed = parse_reply(MockClient(mode="full").complete(payload).text, q, 2)
    assert parsed.retry == ()
    assert score_answer(q, answers[0], parsed.items[1]).score == q.max_score
