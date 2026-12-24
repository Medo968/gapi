"""G4 - smoke_t7.py exit codes, two-answer batch, returned model name.

Any FAIL line must exit 1, for both providers. With --go, send one two-answer
batch and fail if parse_reply reports it dirty. Print the returned model name.

SYNTHETIC only (rule 9): no network, no spend. Everything HTTP-facing is
monkeypatched.
"""

from __future__ import annotations

import sys

import pytest

import evals.smoke_t7 as smoke
from gapi.llm import LLMReply, TokenUsage

pytestmark = pytest.mark.synthetic

SLUG = "deepseek/deepseek-v4.1-flash-1214"
PROVIDER = "together"


def _fake_get_ok(slug=SLUG):
    def fake_get(url, **kw):
        class R:
            def json(self):
                return {"data": [{
                    "id": slug, "name": "x", "pricing": {},
                    "supported_parameters": [], "revision": "1214",
                }]}
        return R()
    return fake_get


def _fake_get_missing():
    def fake_get(url, **kw):
        class R:
            def json(self):
                return {"data": []}
        return R()
    return fake_get


def _ok_reply(model="returned-model", provider=PROVIDER, cached=50, reasoning=0, thinking=""):
    return LLMReply(
        text="1|-", model=model, provider=provider,
        usage=TokenUsage(
            prompt_tokens=100, completion_tokens=1,
            reasoning_tokens=reasoning, cached_prompt_tokens=cached, total_tokens=101,
        ),
        thinking=thinking,
    )


def _clean_batch_reply(model="returned-model", provider=PROVIDER):
    return LLMReply(text="1|-\n2|-", model=model, provider=provider, usage=TokenUsage())


def _dirty_batch_reply(model="returned-model", provider=PROVIDER):
    return LLMReply(text="definitely not grammar", model=model, provider=provider, usage=TokenUsage())


def _make_or_class(probe_reply, batch_reply):
    class C:
        calls: list = []
        def __init__(self, api_key, model, provider_only, max_retries=4, **kw):
            self._i = 0
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def close(self): pass
        def complete(self, prompt):
            type(self).calls.append(prompt)
            self._i += 1
            if self._i <= 2:
                return probe_reply
            return batch_reply
    return C


def _make_ollama_class(probe_reply, batch_reply):
    class C:
        calls: list = []
        def __init__(self, model, base_url, num_ctx, max_retries=1, **kw):
            self._i = 0
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def close(self): pass
        def complete(self, prompt):
            type(self).calls.append(prompt)
            self._i += 1
            if self._i <= 2:
                return probe_reply
            return batch_reply
    return C


# ---- OpenRouter ----

def test_openrouter_list_fail_exits_1_without_go(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "openrouter", "--model", SLUG])
    monkeypatch.setattr(smoke.httpx, "get", _fake_get_missing())
    assert smoke.main() == 1


def test_openrouter_list_ok_exits_0_without_go(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "openrouter", "--model", SLUG])
    monkeypatch.setattr(smoke.httpx, "get", _fake_get_ok())
    assert smoke.main() == 0


def test_openrouter_go_wrong_provider_exits_1(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "openrouter", "--model", SLUG, "--go"])
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(smoke.httpx, "get", _fake_get_ok())
    C = _make_or_class(_ok_reply(provider="wrong-provider", cached=50), _clean_batch_reply())
    monkeypatch.setattr(smoke, "OpenRouterClient", C)
    assert smoke.main() == 1


def test_openrouter_go_missing_key_exits_1(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "openrouter", "--model", SLUG, "--go"])
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(smoke.httpx, "get", _fake_get_ok())
    C = _make_or_class(_ok_reply(), _clean_batch_reply())
    monkeypatch.setattr(smoke, "OpenRouterClient", C)
    assert smoke.main() == 1


def test_openrouter_go_all_ok_exits_0_with_batch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "openrouter", "--model", SLUG, "--go"])
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(smoke.httpx, "get", _fake_get_ok())
    C = _make_or_class(_ok_reply(cached=50), _clean_batch_reply())
    monkeypatch.setattr(smoke, "OpenRouterClient", C)
    assert smoke.main() == 0
    assert len(C.calls) == 3, f"expected 2 probes + 1 batch, got {len(C.calls)}"


def test_openrouter_go_dirty_batch_exits_1(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "openrouter", "--model", SLUG, "--go"])
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(smoke.httpx, "get", _fake_get_ok())
    C = _make_or_class(_ok_reply(cached=50), _dirty_batch_reply())
    monkeypatch.setattr(smoke, "OpenRouterClient", C)
    assert smoke.main() == 1


def test_openrouter_go_prints_returned_model(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "openrouter", "--model", SLUG, "--go"])
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(smoke.httpx, "get", _fake_get_ok())
    C = _make_or_class(
        _ok_reply(model="provider-returned-model-1017", cached=50),
        _clean_batch_reply(model="provider-returned-model-1017"),
    )
    monkeypatch.setattr(smoke, "OpenRouterClient", C)
    smoke.main()
    out = capsys.readouterr().out
    assert "provider-returned-model-1017" in out


# ---- Ollama ----

def test_ollama_list_fail_exits_1(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "ollama", "--model", "test:latest"])
    monkeypatch.setattr(smoke, "ollama_models", lambda *a, **kw: [])
    assert smoke.main() == 1


def test_ollama_go_thinking_text_exits_1(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "ollama", "--model", "test:latest", "--go"])
    monkeypatch.setattr(smoke, "ollama_models", lambda *a, **kw: ["test:latest"])
    C = _make_ollama_class(
        _ok_reply(model="test:latest", provider="ollama", cached=0, thinking="hmm"),
        _clean_batch_reply(model="test:latest", provider="ollama"),
    )
    monkeypatch.setattr(smoke, "OllamaClient", C)
    assert smoke.main() == 1


def test_ollama_go_dirty_batch_exits_1(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "ollama", "--model", "test:latest", "--go"])
    monkeypatch.setattr(smoke, "ollama_models", lambda *a, **kw: ["test:latest"])
    C = _make_ollama_class(
        _ok_reply(model="test:latest", provider="ollama", cached=0),
        _dirty_batch_reply(model="test:latest", provider="ollama"),
    )
    monkeypatch.setattr(smoke, "OllamaClient", C)
    assert smoke.main() == 1


def test_ollama_go_all_ok_exits_0_with_batch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["smoke_t7.py", "--provider", "ollama", "--model", "test:latest", "--go"])
    monkeypatch.setattr(smoke, "ollama_models", lambda *a, **kw: ["test:latest"])
    C = _make_ollama_class(
        _ok_reply(model="test:latest", provider="ollama", cached=0),
        _clean_batch_reply(model="test:latest", provider="ollama"),
    )
    monkeypatch.setattr(smoke, "OllamaClient", C)
    assert smoke.main() == 0
    assert len(C.calls) == 3
