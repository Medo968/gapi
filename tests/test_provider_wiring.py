"""F2 - the provider slug must reach the request body, not just the label.

SYNTHETIC only (rule 9): httpx.MockTransport, no network, no spend, fake key.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

import gapi.llm as llm
from gapi import cli

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]
QUESTION = ROOT / "samples" / "question_ar.json"

CANNED = {
    "choices": [{"message": {"content": "1|R1"}}],
    "usage": {},
    "provider": "SAIL Research",
    "model": "synthetic-model",
}


@pytest.fixture
def bodies(monkeypatch):
    """Force every httpx.Client built inside gapi.llm onto a MockTransport."""
    sent: list[dict] = []
    real_client = httpx.Client

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=CANNED)

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(llm.httpx, "Client", factory)
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-test-key")
    return sent


def _answers(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text(
        json.dumps({"submission_id": "S1", "student_id": "STU-1", "answer": "synthetic answer"}) + "\n",
        encoding="utf-8",
    )
    return path


def _cli_run(tmp_path, *extra):
    return cli.main([
        "grade",
        "--question", str(QUESTION),
        "--answers", str(_answers(tmp_path)),
        "--out", str(tmp_path / "out" / "grades.jsonl"),
        "--provider", "openrouter",
        *extra,
    ])


def _eval_run(monkeypatch, *extra):
    import evals.run_eval as run_eval
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--plumbing", "--provider", "openrouter", *extra])
    run_eval.main()


def test_cli_body_uses_default_slug(bodies, tmp_path, monkeypatch):
    monkeypatch.delenv("GAPI_PROVIDER_ONLY", raising=False)
    assert _cli_run(tmp_path) == 0
    assert bodies, "no request was sent"
    assert bodies[0]["provider"]["only"] == ["together"]


def test_eval_body_uses_default_slug(bodies, monkeypatch):
    monkeypatch.delenv("GAPI_PROVIDER_ONLY", raising=False)
    _eval_run(monkeypatch)
    assert bodies, "no request was sent"
    assert bodies[0]["provider"]["only"] == ["together"]


def test_cli_body_honours_env_slug(bodies, tmp_path, monkeypatch):
    monkeypatch.setenv("GAPI_PROVIDER_ONLY", "synthetic-other-provider")
    assert _cli_run(tmp_path) == 0
    assert bodies[0]["provider"]["only"] == ["synthetic-other-provider"]


def test_eval_body_honours_env_slug(bodies, monkeypatch):
    monkeypatch.setenv("GAPI_PROVIDER_ONLY", "synthetic-other-provider")
    _eval_run(monkeypatch)
    assert bodies[0]["provider"]["only"] == ["synthetic-other-provider"]


def test_privacy_flags_are_preserved(bodies, tmp_path, monkeypatch):
    monkeypatch.delenv("GAPI_PROVIDER_ONLY", raising=False)
    assert _cli_run(tmp_path) == 0
    assert bodies[0]["provider"]["allow_fallbacks"] is False
    assert bodies[0]["provider"]["data_collection"] == "deny"


def test_cli_openrouter_model_default(bodies, tmp_path, monkeypatch):
    monkeypatch.delenv("GAPI_MODEL", raising=False)
    monkeypatch.delenv("GAPI_PROVIDER_ONLY", raising=False)
    assert _cli_run(tmp_path) == 0
    assert bodies[0]["model"] == "deepseek/deepseek-v4.1-flash-1214"


def test_cli_openrouter_model_from_env(bodies, tmp_path, monkeypatch):
    monkeypatch.setenv("GAPI_MODEL", "synthetic/env-model")
    assert _cli_run(tmp_path) == 0
    assert bodies[0]["model"] == "synthetic/env-model"


def test_eval_openrouter_model_default(bodies, monkeypatch):
    monkeypatch.delenv("GAPI_MODEL", raising=False)
    _eval_run(monkeypatch)
    assert bodies[0]["model"] == "deepseek/deepseek-v4.1-flash-1214"


def test_provider_only_is_required():
    with pytest.raises(TypeError):
        llm.OpenRouterClient(api_key="synthetic-test-key", model="m")


def _fake_ollama(monkeypatch, seen):
    class FakeOllama:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def complete(self, prompt):
            return llm.LLMReply(
                text="1|R1", model=seen.get("model", ""), provider="ollama",
                usage=llm.TokenUsage(),
            )
    monkeypatch.setattr(cli, "OllamaClient", FakeOllama)


def _cli_ollama(tmp_path):
    return cli.main([
        "grade", "--question", str(QUESTION),
        "--answers", str(_answers(tmp_path)),
        "--out", str(tmp_path / "o" / "g.jsonl"),
        "--provider", "ollama",
    ])


def test_cli_ollama_model_default(monkeypatch, tmp_path):
    monkeypatch.delenv("GAPI_OLLAMA_MODEL", raising=False)
    seen = {}
    _fake_ollama(monkeypatch, seen)
    assert _cli_ollama(tmp_path) == 0
    assert seen["model"] == llm.DEFAULT_OLLAMA_MODEL


def test_cli_ollama_model_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GAPI_OLLAMA_MODEL", "synthetic/env-ollama")
    seen = {}
    _fake_ollama(monkeypatch, seen)
    assert _cli_ollama(tmp_path) == 0
    assert seen["model"] == "synthetic/env-ollama"


def test_cli_cost_printed_for_sail(bodies, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GAPI_PROVIDER_ONLY", raising=False)
    assert _cli_run(tmp_path) == 0
    out = capsys.readouterr().out
    assert "cost_usd=n/a" not in out, out
    assert "cost_usd=" in out, out


def test_cli_cost_na_for_other_slug(bodies, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GAPI_PROVIDER_ONLY", "synthetic-other-provider")
    assert _cli_run(tmp_path) == 0
    assert "cost_usd=n/a" in capsys.readouterr().out
