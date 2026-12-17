"""T7 live smoke test. RUN BY A HUMAN. Two providers.

    python evals/smoke_t7.py --provider ollama                 # free, local
    python evals/smoke_t7.py --provider ollama --go            # local, no spend
    python evals/smoke_t7.py --provider openrouter             # free model list
    python evals/smoke_t7.py --provider openrouter --go        # spends credit

OpenRouter checks: slug exists, provider is SAIL Research, reasoning tokens 0,
cached prompt tokens on the second identical-prefix call.
Ollama checks: model is installed, no thinking text, context not truncated.
Ollama exposes no cached-token counter, so that check is reported N/A.

Everything sent is SYNTHETIC plumbing data from samples/, never student data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gapi.llm import (  # noqa: E402
    DEFAULT_OLLAMA_MODEL,
    OllamaClient,
    OpenRouterClient,
    ollama_models,
    resolve_model_name,
    resolve_ollama_model,
    resolve_openrouter_model,
    resolve_provider_slug,
)
from gapi.normalize import normalize                               # noqa: E402
from gapi.parser import parse_reply                                # noqa: E402
from gapi.prompts import PROMPT_VERSION, build_prefix              # noqa: E402
from gapi.rubric import load_question                              # noqa: E402

MODELS_URL = "https://openrouter.ai/api/v1/models"
OPEN = "\u27e6"
CLOSE = "\u27e7"
PROBE_ANSWER = "\u0644\u0627 \u0623\u0639\u0631\u0641"


_FAILS: list[str] = []


def ok(m): print(f"OK    {m}")
def fail(m): _FAILS.append(m); print(f"FAIL  {m}")
def warn(m): print(f"WARN  {m}")
def na(m): print(f"N/A   {m}")


def _prompt():
    root = Path(__file__).resolve().parents[1]
    question = load_question(root / "samples" / "question_ar.json")
    grader, _ = normalize(PROBE_ANSWER, question)
    return build_prefix(question) + f"1|{OPEN}{grader}{CLOSE}\n"


def _two_answer_batch(client, label):
    """G4: send one two-answer batch and fail if parse_reply reports it dirty."""
    root = Path(__file__).resolve().parents[1]
    question = load_question(root / "samples" / "question_ar.json")
    g1, _ = normalize(PROBE_ANSWER, question)
    g2, _ = normalize("H2O", question)
    prompt = build_prefix(question) + f"1|{OPEN}{g1}{CLOSE}\n2|{OPEN}{g2}{CLOSE}\n"
    reply = client.complete(prompt)
    parsed = parse_reply(reply.text, question, 2)
    if parsed.dirty:
        fail(f"{label}: two-answer batch reply is dirty: {parsed.errors}")
    else:
        ok(f"{label}: two-answer batch parsed cleanly")


def openrouter_list(slug):
    print(f"--- A: GET {MODELS_URL} ---")
    models = httpx.get(MODELS_URL, timeout=30.0).json().get("data", [])
    match = next((m for m in models if m.get("id") == slug), None)
    if match is None:
        fail(f"slug {slug} not found. deepseek slugs: "
             f"{[m['id'] for m in models if 'deepseek' in m.get('id','')]}")
        return None
    ok(f"slug found: {slug}")
    print(json.dumps({k: match[k] for k in ("id", "name", "pricing", "supported_parameters")
                      if k in match}, indent=2)[:1500])
    if "1017" not in json.dumps(match):
        warn('no "1017" in the model object; SAIL Research revision unconfirmed')
    return match


def openrouter_go(slug):
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key or key.startswith("sk-or-..."):
        fail("OPENROUTER_API_KEY is unset or still the placeholder; cannot send completions")
        return
    prompt = _prompt()
    print(f"--- B/C/D: two identical calls, prompt_version={PROMPT_VERSION}, {len(prompt)} chars ---")
    replies = []
    with OpenRouterClient(
        api_key=key, model=slug, provider_only=(resolve_provider_slug(),), max_retries=2
    ) as client:
        for n in (1, 2):
            r = client.complete(prompt)
            replies.append(r)
            print(f"call {n}: model={r.model!r} provider={r.provider!r} text={r.text!r} usage={r.usage}")
        print("--- E: two-answer batch, parse_reply must report clean ---")
        _two_answer_batch(client, "E")
    first, second = replies
    target = "".join(c for c in resolve_provider_slug() if c.isalnum()).lower()
    got = "".join(c for c in first.provider if c.isalnum()).lower()
    (ok if got == target else fail)(f"B: provider={first.provider!r} (expected slug with alnum {target!r})")
    if first.usage.reasoning_tokens == 0 and second.usage.reasoning_tokens == 0:
        ok("C: reasoning tokens are 0 on both calls")
    else:
        fail(f"C: reasoning tokens {first.usage.reasoning_tokens}/{second.usage.reasoning_tokens}")
    if second.usage.cached_prompt_tokens > 0:
        ok(f"D: cached prompt tokens on call 2 = {second.usage.cached_prompt_tokens}")
    else:
        warn("D: no cached prompt tokens reported on call 2")

def ollama_list(base_url, model):
    print(f"--- A: GET {base_url}/api/tags ---")
    try:
        names = ollama_models(base_url)
    except Exception as exc:
        fail(f"cannot reach Ollama at {base_url}: {exc}")
        return None
    print("installed models: " + ", ".join(names))
    resolved = resolve_model_name(model, names)
    if resolved is None:
        fail(f"model {model!r} is not installed. Pick one from the list above.")
        return None
    ok(f"model present: {resolved}")
    return resolved


def ollama_go(base_url, model, num_ctx):
    prompt = _prompt()
    print(f"--- B/C/D: two identical local calls, {len(prompt)} chars, num_ctx={num_ctx} ---")
    replies = []
    with OllamaClient(model=model, base_url=base_url, num_ctx=num_ctx, max_retries=1) as client:
        for n in (1, 2):
            r = client.complete(prompt)
            replies.append(r)
            print(f"call {n}: model={r.model!r} text={r.text!r} usage={r.usage}")
        print("--- E: two-answer batch, parse_reply must report clean ---")
        _two_answer_batch(client, "E")
    first, second = replies
    if first.model.endswith(":cloud"):
        warn(f"B: provider={first.provider!r} but {first.model!r} is CLOUD-hosted: prompts LEAVE this machine")
    else:
        ok(f"B: provider={first.provider!r} (local, no data leaves the machine)")
    if not first.thinking and not second.thinking:
        ok("C: no thinking text returned")
    else:
        fail("C: thinking text present although reasoning was requested off")
    na("D: Ollama exposes no cached-prompt-token counter")
    if first.usage.prompt_tokens >= num_ctx:
        fail(f"prompt tokens {first.usage.prompt_tokens} hit num_ctx {num_ctx}; raise --num-ctx")
    else:
        ok(f"prompt tokens {first.usage.prompt_tokens} fit inside num_ctx {num_ctx}")
    warn("accuracy from a local model is NOT the locked DeepSeek/SAIL Research target")

def main():
    _FAILS.clear()
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=["ollama", "openrouter"], default="ollama")
    p.add_argument("--go", action="store_true")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=os.environ.get("GAPI_OLLAMA_URL", "http://127.0.0.1:11434"))
    p.add_argument("--num-ctx", type=int, default=int(os.environ.get("GAPI_OLLAMA_NUM_CTX", "8192")))
    a = p.parse_args()

    if a.provider == "openrouter":
        slug = resolve_openrouter_model(a.model)
        found = openrouter_list(slug)
        if a.go:
            if found is None:
                return 1
            openrouter_go(slug)
        else:
            print("\nRe-run with --go to spend credit on B/C/D.")
        return 1 if _FAILS else 0

    model = resolve_ollama_model(a.model)
    if not model:
        try:
            names = ollama_models(a.base_url)
        except Exception as exc:
            fail(f"cannot reach Ollama at {a.base_url}: {exc}")
            return 1
        print("installed models: " + ", ".join(names))
        fail("no model chosen. Re-run with --model <name> from that list.")
        return 1
    resolved = ollama_list(a.base_url, model)
    if resolved is None:
        return 1
    if a.go:
        ollama_go(a.base_url, resolved, a.num_ctx)
    else:
        print("\nRe-run with --go to send two local completions (no spend).")
    return 1 if _FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
