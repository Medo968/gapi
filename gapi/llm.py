"""LLM clients (T7).

One LLMClient protocol, two implementations:

  MockClient        offline and deterministic. Powers tests and the offline CLI.
  OpenRouterClient  live calls, Phase 1 target: DeepSeek V4.1 Flash through
                    OpenRouter, provider selected by GAPI_PROVIDER_ONLY
                    (default together), temperature 0, reasoning off.

Honoured here: timeout plus exponential backoff with jitter on 429 and 5xx,
token usage parsed and logged on every call, and provider policy sent in every
request body (fix F10 context: reasoning requested OFF and logged).

Nothing in this module knows about students. It ships the prompt it is given.
"""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, runtime_checkable

import httpx

logger = logging.getLogger("gapi.llm")

DEFAULT_URL = "https://openrouter.ai/api/v1/chat/completions"

_ANSWER_LINE = re.compile(r"^(\d+)\|<ans_[a-z0-9_]+>", re.MULTILINE)
_ITEM_LINE = re.compile(r"^- ([RP]\d+)(?:\|[+-]|\s+\[)", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_prompt_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class LLMReply:
    text: str
    model: str
    provider: str
    usage: TokenUsage
    thinking: str = ""
    truncated: bool = False


class LLMError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, attempts: int = 0):
        super().__init__(message)
        self.status = status
        self.attempts = attempts


class LLMFatalError(LLMError):
    """Configuration-level provider failure (HTTP 401/402/404, missing key).
    Never retried, never caught by the pipeline, exits the CLI non-zero and
    keeps the partial file. There is no point retrying: the key is wrong,
    the account is out of credit, or the model/endpoint does not exist."""
    pass


class ProviderUnavailable(Exception):
    """J4: raised when the consecutive-failure breaker trips in a Pipeline
    grade() call. NOT an LLMError: the worker catches it in run_once, leaves
    rows pending, and backs off exponentially. It never exits the worker."""
    pass


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, prompt: str) -> LLMReply:
        ...


# ------------------------------------------------------------------ parsing --
def _dig(raw: Mapping, *keys):
    current = raw
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _count(value) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def parse_usage(raw: Mapping) -> TokenUsage:
    reasoning = _dig(raw, "completion_tokens_details", "reasoning_tokens")
    if reasoning is None:
        reasoning = raw.get("reasoning_tokens")
    cached = _dig(raw, "prompt_tokens_details", "cached_tokens")
    if cached is None:
        cached = raw.get("prompt_tokens_cached")
    return TokenUsage(
        prompt_tokens=_count(raw.get("prompt_tokens")),
        completion_tokens=_count(raw.get("completion_tokens")),
        reasoning_tokens=_count(reasoning),
        cached_prompt_tokens=_count(cached),
        total_tokens=_count(raw.get("total_tokens")),
    )


def validate_no_reasoning(usage: TokenUsage) -> None:
    """F10: the smoke test fails if the model spent any reasoning tokens."""
    if usage.reasoning_tokens > 0:
        raise LLMError(f"reasoning tokens present: {usage.reasoning_tokens}, expected 0")


# ------------------------------------------------------------------- mock ----
def _prompt_indices(prompt: str) -> list[int]:
    return [int(n) for n in _ANSWER_LINE.findall(prompt)]


def _dash_responder(prompt: str) -> str:
    return "\n".join(f"{i}|-" for i in _prompt_indices(prompt))


def _full_responder(prompt: str) -> str:
    items = ",".join(_ITEM_LINE.findall(prompt)) or "-"
    return "\n".join(f"{i}|{items}" for i in _prompt_indices(prompt))


class MockClient:
    """Deterministic, offline. mode='dash' scores zero; mode='full' awards
    every rubric item. Supply responder for anything else."""

    def __init__(
        self,
        responder: Callable[[str], str] | None = None,
        mode: str = "dash",
        *,
        tokens_per_call: int = 0,
    ):
        if tokens_per_call < 0:
            raise ValueError("tokens_per_call must be >= 0")
        self._tokens_per_call = tokens_per_call
        if responder is not None:
            self._responder = responder
        elif mode == "dash":
            self._responder = _dash_responder
        elif mode == "full":
            self._responder = _full_responder
        else:
            raise ValueError(f"unknown mock mode: {mode!r}")

    def complete(self, prompt: str) -> LLMReply:
        return LLMReply(
            text=self._responder(prompt),
            model="mock",
            provider="mock",
            usage=TokenUsage(
                prompt_tokens=self._tokens_per_call,
                completion_tokens=0,
                total_tokens=self._tokens_per_call,
            ),
        )


# --------------------------------------------------------------- openrouter --
class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        provider_only: tuple[str, ...] | None,
        allow_fallbacks: bool = False,
        data_collection: str = "deny",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        reasoning: Mapping | None = None,
        url: str = DEFAULT_URL,
        timeout: float = 60.0,
        max_retries: int = 4,
        backoff_base: float = 1.0,
        backoff_cap: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        gate=None,
    ):
        if not api_key:
            raise ValueError("an OpenRouter api key is required")
        self.model = model
        self.provider_only = provider_only
        self.url = url
        self.max_retries = max_retries
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._sleep = sleep
        self._gate = gate
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "X-Title": "GAPI",
        }
        self._reasoning = dict(reasoning) if reasoning is not None else {
            "enabled": False,
            "exclude": True,
        }
        self._body_fixed = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning": self._reasoning,
            "provider": {
                "only": list(provider_only) if provider_only else [],
                "allow_fallbacks": allow_fallbacks,
                "data_collection": data_collection,
            },
        }
        self._client = httpx.Client(timeout=timeout, transport=transport)

    # -- lifecycle -----------------------------------------------------------
    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- request -------------------------------------------------------------
    def _payload(self, prompt: str) -> dict:
        return {
            **self._body_fixed,
            "messages": [{"role": "user", "content": prompt}],
        }

    def _delay(self, attempt: int) -> float:
        return min(self._backoff_cap, self._backoff_base * (2 ** (attempt - 1))) + random.uniform(
            0.0, self._backoff_base
        )

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        value = response.headers.get("retry-after")
        if value is None:
            return None
        try:
            return float(value)
        except ValueError:
            return None

    def complete(self, prompt: str) -> LLMReply:
        payload = self._payload(prompt)
        max_attempts = self.max_retries + 1
        est_tokens = len(prompt) // 3

        for attempt in range(1, max_attempts + 1):
            if self._gate is not None:
                self._gate.acquire(est_tokens)
            try:
                response = self._client.post(self.url, json=payload, headers=self._headers)
            except httpx.TransportError as exc:
                if attempt >= max_attempts:
                    raise LLMError(
                        f"transport failure after {attempt} attempts: {exc}", attempts=attempt
                    ) from exc
                self._sleep(self._delay(attempt))
                continue

            if response.status_code == 200:
                try:
                    data = response.json()
                except Exception as exc:
                    if attempt >= max_attempts:
                        raise LLMError(
                            f"HTTP 200 but response is not JSON after {attempt} attempts: {exc}",
                            attempts=attempt,
                        ) from exc
                    delay = self._delay(attempt)
                    logger.warning(
                        "retrying after HTTP 200 with non-JSON body (attempt %d/%d, sleep %.1fs): %s",
                        attempt, max_attempts, delay, exc,
                    )
                    self._sleep(delay)
                    continue
                if not isinstance(data, dict):
                    if attempt >= max_attempts:
                        raise LLMError(
                            f"HTTP 200 but response is not a JSON object after {attempt} attempts",
                            attempts=attempt,
                        )
                    delay = self._delay(attempt)
                    logger.warning(
                        "retrying after HTTP 200 with non-object body (attempt %d/%d, sleep %.1fs)",
                        attempt, max_attempts, delay,
                    )
                    self._sleep(delay)
                    continue
                # G2: a 200 body with an "error" object and no "choices" is a
                # provider-side transient failure; retry it like a 5xx.
                if "choices" not in data and isinstance(data.get("error"), dict):
                    if attempt >= max_attempts:
                        raise LLMError(
                            f"HTTP 200 with provider error body after {attempt} attempts: "
                            f"{data.get('error', {}).get('message', 'unknown')}",
                            attempts=attempt,
                        )
                    delay = self._delay(attempt)
                    logger.warning(
                        "retrying after HTTP 200 with provider error body "
                        "(attempt %d/%d, sleep %.1fs): %s",
                        attempt, max_attempts, delay,
                        data.get("error", {}).get("message", "unknown"),
                    )
                    self._sleep(delay)
                    continue
                reply = self._reply(data)
                if self._gate is not None:
                    self._gate.adjust(reply.usage.total_tokens - est_tokens)
                return reply

            if response.status_code == 429 or response.status_code >= 500:
                if attempt >= max_attempts:
                    raise LLMError(
                        f"HTTP {response.status_code} after {attempt} attempts",
                        status=response.status_code,
                        attempts=attempt,
                    )
                delay = self._delay(attempt)
                retry_after = self._retry_after(response)
                if retry_after is not None:
                    delay = max(delay, retry_after)
                if self._gate is not None:
                    self._gate.penalize(delay)
                logger.warning(
                    "retrying after HTTP %d (attempt %d/%d, sleep %.1fs)",
                    response.status_code, attempt, max_attempts, delay,
                )
                self._sleep(delay)
                continue

            # G2: 401/402/404 are configuration errors; never retry.
            if response.status_code in (401, 402, 404):
                raise LLMFatalError(
                    f"HTTP {response.status_code}: {response.text[:200]}",
                    status=response.status_code,
                    attempts=attempt,
                )

            raise LLMError(
                f"HTTP {response.status_code}: {response.text[:200]}",
                status=response.status_code,
                attempts=attempt,
            )

        raise AssertionError("unreachable retry loop exit")

    def _reply(self, data: Mapping) -> LLMReply:
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("malformed completion response") from exc
        usage = parse_usage(data.get("usage") or {})
        provider = str(data.get("provider") or "")
        if not provider:
            provider = self.provider_only[0] if self.provider_only else "openrouter"
        model = str(data.get("model") or self.model)
        logger.info(
            "llm usage model=%s provider=%s prompt=%d completion=%d reasoning=%d cached=%d",
            model, provider, usage.prompt_tokens, usage.completion_tokens,
            usage.reasoning_tokens, usage.cached_prompt_tokens,
        )
        if usage.reasoning_tokens:
            logger.warning("reasoning tokens present: %d (expected 0)", usage.reasoning_tokens)
        truncated = finish_reason == "length"
        if truncated:
            logger.warning("reply was truncated (finish_reason=length)")
        return LLMReply(text=text or "", model=model, provider=provider,
                        usage=usage, truncated=truncated)


# ------------------------------------------------------------------ ollama ----
OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "medo-fast:latest"


# F2: single source of truth for provider slug and model defaults.
DEFAULT_PROVIDER_SLUG = "together"
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214"


def resolve_provider_slug() -> str:
    """Return the configured provider slug (env GAPI_PROVIDER_ONLY, else default)."""
    import os
    return os.environ.get("GAPI_PROVIDER_ONLY") or DEFAULT_PROVIDER_SLUG


def resolve_openrouter_model(cli_arg):
    """Resolve openrouter model: CLI arg > GAPI_MODEL > default slug."""
    import os
    return cli_arg or os.environ.get("GAPI_MODEL") or DEFAULT_OPENROUTER_MODEL


def resolve_ollama_model(cli_arg):
    """Resolve ollama model: CLI arg > GAPI_OLLAMA_MODEL > DEFAULT_OLLAMA_MODEL."""
    import os
    return cli_arg or os.environ.get("GAPI_OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL


def parse_ollama_usage(raw: Mapping) -> TokenUsage:
    """Ollama reports prompt_eval_count / eval_count. It exposes neither a
    reasoning-token count nor a cached-prompt count, so those stay 0 and the
    smoke test treats them as N/A rather than as evidence."""
    prompt = _count(raw.get("prompt_eval_count"))
    completion = _count(raw.get("eval_count"))
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=0,
        cached_prompt_tokens=0,
        total_tokens=prompt + completion,
    )


def ollama_models(base_url: str = OLLAMA_URL, timeout: float = 10.0) -> list[str]:
    response = httpx.get(f"{base_url}/api/tags", timeout=timeout)
    response.raise_for_status()
    return [m["name"] for m in response.json().get("models", [])]


class OllamaClient:
    """Local provider. No key, no spend, no data leaving the machine.

    AMENDMENT to section 1 (authorized by Medo): a third LLMClient implementation
    alongside MockClient and OpenRouterClient. Grades from this client are NOT
    comparable to the locked DeepSeek/Together target and must always be
    labelled with the actual local model name.

    num_ctx is set explicitly on every call. Ollama's default context is small
    and would SILENTLY TRUNCATE the rubric prefix, which would produce confident
    wrong grades. Raise it if your batches are long.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = OLLAMA_URL,
        temperature: float = 0.0,
        num_predict: int = 1024,
        num_ctx: int = 8192,
        think: bool | None = False,
        keep_alive: str = "5m",
        timeout: float = 120.0,
        max_retries: int = 2,
        backoff_base: float = 1.0,
        backoff_cap: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not model:
            raise ValueError("an ollama model name is required")
        if model.endswith(":cloud"):
            logger.warning(
                "ollama model %s is cloud-hosted: prompts will LEAVE this machine", model
            )
        self.model = model
        self.url = f"{base_url.rstrip('/')}/api/chat"
        self.base_url = base_url
        self.max_retries = max_retries
        self.num_ctx = num_ctx
        self._think = think
        self._keep_alive = keep_alive
        self._temperature = temperature
        self._num_predict = num_predict
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._sleep = sleep
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _payload(self, prompt: str, *, with_think: bool) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._num_predict,
                "num_ctx": self.num_ctx,
            },
        }
        if with_think and self._think is not None:
            body["think"] = self._think
        return body

    def _delay(self, attempt: int) -> float:
        return min(self._backoff_cap, self._backoff_base * (2 ** (attempt - 1))) + random.uniform(
            0.0, self._backoff_base
        )

    def complete(self, prompt: str) -> LLMReply:
        max_attempts = self.max_retries + 1
        send_think = self._think is not None
        attempt = 0

        while True:
            attempt += 1
            try:
                response = self._client.post(self.url, json=self._payload(prompt, with_think=send_think))
            except httpx.TransportError as exc:
                if attempt >= max_attempts:
                    raise LLMError(
                        f"transport failure after {attempt} attempts: {exc}. "
                        f"Is Ollama running at {self.base_url}?",
                        attempts=attempt,
                    ) from exc
                self._sleep(self._delay(attempt))
                continue

            if response.status_code == 200:
                try:
                    data = response.json()
                except Exception as exc:
                    if attempt >= max_attempts:
                        raise LLMError(
                            f"HTTP 200 but response is not JSON after {attempt} attempts: {exc}",
                            attempts=attempt,
                        ) from exc
                    delay = self._delay(attempt)
                    logger.warning(
                        "retrying after HTTP 200 with non-JSON body (attempt %d/%d, sleep %.1fs): %s",
                        attempt, max_attempts, delay, exc,
                    )
                    self._sleep(delay)
                    continue
                if not isinstance(data, dict):
                    if attempt >= max_attempts:
                        raise LLMError(
                            f"HTTP 200 but response is not a JSON object after {attempt} attempts",
                            attempts=attempt,
                        )
                    delay = self._delay(attempt)
                    logger.warning(
                        "retrying after HTTP 200 with non-object body (attempt %d/%d, sleep %.1fs)",
                        attempt, max_attempts, delay,
                    )
                    self._sleep(delay)
                    continue
                return self._reply(data)

            # Older / non-thinking models reject the think field outright.
            if response.status_code == 400 and send_think and "think" in response.text.lower():
                logger.warning("ollama model %s rejected 'think'; retrying without it", self.model)
                send_think = False
                attempt -= 1
                continue

            if response.status_code == 429 or response.status_code >= 500:
                if attempt >= max_attempts:
                    raise LLMError(
                        f"HTTP {response.status_code} after {attempt} attempts",
                        status=response.status_code,
                        attempts=attempt,
                    )
                self._sleep(self._delay(attempt))
                continue

            raise LLMError(
                f"HTTP {response.status_code}: {response.text[:200]}",
                status=response.status_code,
                attempts=attempt,
            )

    def _reply(self, data: Mapping) -> LLMReply:
        message = data.get("message") or {}
        text = message.get("content")
        if text is None:
            raise LLMError("malformed ollama response: no message.content")
        thinking = message.get("thinking") or ""
        usage = parse_ollama_usage(data)
        model = str(data.get("model") or self.model)
        logger.info(
            "llm usage model=%s provider=ollama prompt=%d completion=%d num_ctx=%d",
            model, usage.prompt_tokens, usage.completion_tokens, self.num_ctx,
        )
        if thinking:
            logger.warning(
                "ollama returned thinking text (%d chars) although reasoning was requested off",
                len(thinking),
            )
        truncated = data.get("done_reason") == "length"
        if truncated:
            logger.warning("ollama reply was truncated (done_reason=length)")
        return LLMReply(
            text=text, model=model, provider="ollama", usage=usage,
            thinking=thinking, truncated=truncated,
        )


def resolve_model_name(requested: str, installed: list[str]) -> str | None:
    """Ollama inference accepts a bare name and resolves it to :latest, but
    /api/tags always reports an explicit tag. Match both forms.

    A bare name must NEVER resolve to a non-latest tag: silently turning
    'deepseek-v4.1-flash' into 'deepseek-v4.1-flash:cloud' would send student
    answers off the machine without anyone choosing that.
    """

    def canon(name: str) -> str:
        return name if ":" in name else name + ":latest"

    target = canon(requested)
    for name in installed:
        if canon(name) == target:
            return name
    return None

class UsageRecorder:
    """Wraps any LLMClient and sums token usage across calls.

    Used by cli.py and run_eval.py so the token report comes from what the
    model actually consumed, not from hand-typed CLI flags.
    """

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0

    def complete(self, prompt: str):
        reply = self.inner.complete(prompt)
        self.calls += 1
        self.prompt_tokens += reply.usage.prompt_tokens
        self.completion_tokens += reply.usage.completion_tokens
        self.reasoning_tokens += reply.usage.reasoning_tokens
        self.cached_tokens += reply.usage.cached_prompt_tokens
        return reply

DEFAULT_GOOGLE_AI_STUDIO_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GOOGLE_MODEL = "gemma-4-26b-a4b-it"


class GoogleAIStudioClient(OpenRouterClient):
    """Google AI Studio (Gemini / Gemma) via its OpenAI-compatible endpoint.

    Uses ``https://generativelanguage.googleapis.com/v1beta/openai/chat/completions``
    with a Bearer API key (``GOOGLE_AI_STUDIO_API_KEY`` or ``GEMINI_API_KEY``).
    Omits OpenRouter-only keys (``provider``, ``reasoning``) from the request body.
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GOOGLE_MODEL,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        url: str = DEFAULT_GOOGLE_AI_STUDIO_URL,
        timeout: float = 60.0,
        max_retries: int = 4,
        backoff_base: float = 1.0,
        backoff_cap: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        gate=None,
        disable_thinking: bool = True,
    ):
        if not api_key:
            raise ValueError("a Google AI Studio api key is required")
        super().__init__(
            api_key=api_key,
            model=model or DEFAULT_GOOGLE_MODEL,
            provider_only=None,
            allow_fallbacks=False,
            data_collection="deny",
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning=None,
            url=url,
            timeout=timeout,
            max_retries=max_retries,
            backoff_base=backoff_base,
            backoff_cap=backoff_cap,
            transport=transport,
            sleep=sleep,
            gate=gate,
        )
        self._body_fixed = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if disable_thinking:
            self._body_fixed["reasoning_effort"] = "none"

    def _payload(self, prompt: str) -> dict:
        return {
            **self._body_fixed,
            "messages": [{"role": "user", "content": prompt}],
        }

    def _reply(self, data: Mapping) -> LLMReply:
        reply = super()._reply(data)
        text, extracted = strip_thought_tags(reply.text)
        thinking = reply.thinking
        if extracted:
            thinking = f"{thinking}\n{extracted}".strip() if thinking else extracted
        return LLMReply(
            text=text,
            model=reply.model,
            provider="google_ai_studio",
            usage=reply.usage,
            thinking=thinking,
            truncated=reply.truncated,
        )


_THOUGHT_TAG_RE = re.compile(r"<thought>(.*?)</thought>", re.IGNORECASE | re.DOTALL)

DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"


class DeepSeekDirectClient(OpenRouterClient):
    """Direct DeepSeek API client (OpenAI-compatible endpoint at api.deepseek.com).

    Supports up to 2,500 concurrent requests with off-peak 50% discount and
    automatic prefix caching ($0.003/M cache hit on deepseek-flash).
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_DEEPSEEK_MODEL,
        url: str = DEFAULT_DEEPSEEK_URL,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        max_retries: int = 4,
        backoff_base: float = 1.0,
        backoff_cap: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        gate=None,
        disable_thinking: bool = True,
    ):
        super().__init__(
            api_key=api_key,
            model=model or DEFAULT_DEEPSEEK_MODEL,
            provider_only=None,
            allow_fallbacks=False,
            data_collection="deny",
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning=None,
            url=url,
            timeout=timeout,
            max_retries=max_retries,
            backoff_base=backoff_base,
            backoff_cap=backoff_cap,
            transport=transport,
            sleep=sleep,
            gate=gate,
        )
        self._body_fixed = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if disable_thinking:
            self._body_fixed["thinking"] = {"type": "disabled"}

    def _payload(self, prompt: str) -> dict:
        return {
            **self._body_fixed,
            "messages": [{"role": "user", "content": prompt}],
        }

    def _reply(self, data: Mapping) -> LLMReply:
        reply = super()._reply(data)
        text, extracted = strip_thought_tags(reply.text)
        thinking = reply.thinking
        if extracted:
            thinking = f"{thinking}\n{extracted}".strip() if thinking else extracted
        return LLMReply(
            text=text,
            model=reply.model,
            provider="deepseek_direct",
            usage=reply.usage,
            thinking=thinking,
            truncated=reply.truncated,
        )


def strip_thought_tags(text: str) -> tuple[str, str]:
    """Strip inline <thought>...</thought> blocks (e.g. Gemma 4) from text.

    Returns ``(clean_text, extracted_thoughts)``.
    """
    if not text or "<thought>" not in text.lower():
        return text, ""
    thoughts = [m.strip() for m in _THOUGHT_TAG_RE.findall(text) if m.strip()]
    cleaned = _THOUGHT_TAG_RE.sub("", text).strip()
    return cleaned, "\n\n".join(thoughts)


# ----------------------------------------------------- provider registry (T7) --
def build_client(settings, *, provider=None, model=None, gate=None):
    """Task 7 provider registry. mock/ollama/google_ai_studio/deepseek_direct/openrouter
    are special; any other non-empty slug is an OpenRouter pin
    (provider_only=(slug,)). Never raises for an unknown slug."""
    slug = provider if provider is not None else settings.provider
    chosen_model = model if model is not None else settings.model
    if slug == "mock":
        return MockClient(mode=settings.mock_mode)
    if slug == "ollama":
        return OllamaClient(model=chosen_model, base_url=settings.ollama_url)
    if slug in ("google_ai_studio", "google", "gemini"):
        key = getattr(settings, "google_ai_studio_key", None) or ""
        return GoogleAIStudioClient(
            api_key=key,
            model=chosen_model or DEFAULT_GOOGLE_MODEL,
            gate=gate,
        )
    if slug in ("deepseek_direct", "deepseek"):
        key = getattr(settings, "deepseek_api_key", None) or ""
        return DeepSeekDirectClient(
            api_key=key,
            model=chosen_model or DEFAULT_DEEPSEEK_MODEL,
            gate=gate,
        )
    if slug == "openrouter":
        pin = None if provider is not None else (settings.provider_only,)
        return OpenRouterClient(api_key=settings.openrouter_key, model=chosen_model,
                                provider_only=pin, gate=gate)
    return OpenRouterClient(api_key=settings.openrouter_key,
                            model=chosen_model or DEFAULT_OPENROUTER_MODEL,
                            provider_only=(slug,), gate=gate)
