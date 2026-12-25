"""Phase 2 task 9 - env-driven settings.

A single Settings object that every entry point (api, worker, analytics) reads
from env, so nothing calls os.environ at random places.

Validation happens in from_env(): batch_size in 20..50 (same as PipelineConfig), interval > 0, port in
1..65535, provider in {mock, ollama, openrouter}, and provider=openrouter
requires OPENROUTER_API_KEY (non-empty, not the placeholder).

from_env() takes an optional mapping so tests never have to mutate os.environ.

SYNTHETIC test data only (rule 9).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .llm import DEFAULT_PROVIDER_SLUG
from .llm import (
    DEFAULT_DEEPSEEK_MODEL,
    DEFAULT_GOOGLE_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_MODEL,
)

_PROVIDERS = ("mock", "ollama", "openrouter", "google_ai_studio", "deepseek_direct")
_PLACEHOLDER_PREFIX = "sk-or-..."

_DEFAULT_MODEL_BY_PROVIDER = {
    "mock": "mock",
    "ollama": DEFAULT_OLLAMA_MODEL,
    "openrouter": DEFAULT_OPENROUTER_MODEL,
    "google_ai_studio": DEFAULT_GOOGLE_MODEL,
    "deepseek_direct": DEFAULT_DEEPSEEK_MODEL,
}


class ConfigError(ValueError):
    """An environment setting is missing, malformed, or out of range."""


@dataclass(frozen=True, slots=True)
class Settings:
    store_path: str
    wal_root: str | None
    storage_root: str | None
    provider: str
    model: str
    mock_mode: str
    ollama_url: str
    openrouter_key: str | None
    batch_size: int
    interval_s: float
    host: str
    port: int
    provider_only: str
    api_token: str | None
    require_auth: bool
    max_request_bytes: int
    pause_file: str | None
    run_token_cap: int
    max_answer_chars: int
    max_batch_items: int
    questions: str | None
    tenant_auth: bool
    auth_skew_s: int
    metrics_token: str | None
    admin_token: str | None = None
    llm_concurrency: int = 4
    llm_max_rps: float = 0.0
    llm_max_tpm: float = 0.0
    worker_fetch: int = 500
    flush_every: int = 500
    max_attempts: int = 3
    webhook_interval_s: float = 15.0
    breaker_fails: int = 5
    outage_backoff_max_s: int = 900
    webhook_concurrency: int = 4
    provider_fallback: str | None = None
    claim_ttl_s: int = 600
    worker_id: str | None = None
    result_link_secret: str | None = None
    google_ai_studio_key: str | None = None
    deepseek_api_key: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        if env is None:
            env = os.environ

        store_path = env.get("GAPI_STORE_PATH") or "gapi.db"

        raw_wal = env.get("GAPI_WAL_ROOT")
        wal_root = raw_wal if raw_wal else None

        raw_stor = env.get("GAPI_STORAGE_ROOT")
        storage_root = raw_stor if raw_stor else None

        provider = env.get("GAPI_PROVIDER") or "mock"
        if provider not in _PROVIDERS:
            raise ConfigError(
                f"provider must be one of {_PROVIDERS}, got {provider!r}"
            )

        model = env.get("GAPI_MODEL") or _DEFAULT_MODEL_BY_PROVIDER[provider]

        mock_mode = env.get("GAPI_MOCK_MODE") or "dash"
        if mock_mode not in ("dash", "full"):
            raise ConfigError(
                f"mock_mode must be one of ('dash', 'full'), got {mock_mode!r}"
            )

        ollama_url = env.get("GAPI_OLLAMA_URL") or "http://127.0.0.1:11434"




        raw_key = env.get("OPENROUTER_API_KEY") or ""
        if provider == "openrouter":
            if not raw_key or raw_key.startswith(_PLACEHOLDER_PREFIX):
                raise ConfigError(
                    "provider=openrouter requires a real OPENROUTER_API_KEY "
                    "(empty or placeholder sk-or-... rejected)"
                )
        openrouter_key = raw_key if raw_key else None

        batch_size = _int_env(env, "GAPI_BATCH_SIZE", 20)
        # Match PipelineConfig (allow_small=False): production requires 20..50.
        if not 20 <= batch_size <= 50:
            raise ConfigError(
                f"batch_size must be between 20 and 50, got {batch_size}"
            )

        interval_s = _float_env(env, "GAPI_INTERVAL_S", 30.0)
        if interval_s <= 0:
            raise ConfigError(
                f"interval_s must be > 0, got {interval_s}"
            )

        host = env.get("GAPI_HOST") or "127.0.0.1"

        # provider_only is passed to OpenRouterClient by the worker. Kept in
        # Settings so the CLI and the worker use the same value. The env var
        # name matches llm.resolve_provider_slug().
        provider_only = env.get("GAPI_PROVIDER_ONLY") or DEFAULT_PROVIDER_SLUG
        provider_fallback = env.get("GAPI_PROVIDER_FALLBACK") or None

        port = _int_env(env, "GAPI_PORT", 8000)
        if not 1 <= port <= 65535:
            raise ConfigError(f"port must be 1..65535, got {port}")

        api_token = env.get("GAPI_API_TOKEN") or None
        require_auth = _bool_env(env, "GAPI_REQUIRE_AUTH", False)
        if require_auth and not api_token:
            raise ConfigError(
                "require_auth=true requires api_token to be set (env GAPI_API_TOKEN)"
            )
        if require_auth and mock_mode == "full":
            raise ConfigError(
                "mock_mode=full is blocked when require_auth=true: "
                "a mock must not grade real students"
            )

        max_request_bytes = _int_env(env, "GAPI_MAX_REQUEST_BYTES", 10_000_000)
        if max_request_bytes <= 0:
            raise ConfigError(
                f"max_request_bytes must be > 0, got {max_request_bytes}"
            )

        max_answer_chars = _int_env(env, "GAPI_MAX_ANSWER_CHARS", 8000)
        if not 1 <= max_answer_chars <= 100000:
            raise ConfigError(
                f"max_answer_chars must be 1..100000, got {max_answer_chars}"
            )

        max_batch_items = max_batch_items_from_env(env)

        raw_questions = env.get("GAPI_QUESTIONS")
        questions = raw_questions if raw_questions else None
        if questions is not None:
            qp = Path(questions)
            if not qp.exists():
                raise ConfigError(f"questions path does not exist: {qp}")
            if not (qp.is_file() or qp.is_dir()):
                raise ConfigError(
                    f"questions path is neither a file nor a directory: {qp}"
                )

        tenant_auth = _bool_env(env, "GAPI_TENANT_AUTH", False)
        auth_skew_s = _int_env(env, "GAPI_AUTH_SKEW_S", 300)
        if auth_skew_s <= 0:
            raise ConfigError(f"auth_skew_s must be > 0, got {auth_skew_s}")
        metrics_token = env.get("GAPI_METRICS_TOKEN") or None
        admin_token = env.get("GAPI_ADMIN_TOKEN") or None
        result_link_secret = env.get("GAPI_RESULT_LINK_SECRET") or None
        pause_file = env.get("GAPI_PAUSE_FILE") or None
        run_token_cap = _int_env(env, "GAPI_RUN_TOKEN_CAP", 0)
        if run_token_cap < 0:
            raise ConfigError(
                f"run_token_cap must be >= 0, got {run_token_cap}"
            )
        llm_concurrency = _int_env(env, "GAPI_LLM_CONCURRENCY", 4)
        if not 1 <= llm_concurrency <= 64:
            raise ConfigError(
                f"llm_concurrency must be 1..64, got {llm_concurrency}"
            )
        llm_max_rps = _float_env(env, "GAPI_LLM_MAX_RPS", 0.0)
        if llm_max_rps < 0:
            raise ConfigError(f"llm_max_rps must be >= 0, got {llm_max_rps}")
        llm_max_tpm = _float_env(env, "GAPI_LLM_MAX_TPM", 0.0)
        if llm_max_tpm < 0:
            raise ConfigError(f"llm_max_tpm must be >= 0, got {llm_max_tpm}")

        worker_fetch = _int_env(env, "GAPI_WORKER_FETCH", 500)
        if worker_fetch < 1:
            raise ConfigError(f"worker_fetch must be >= 1, got {worker_fetch}")
        claim_ttl_s = _int_env(env, "GAPI_CLAIM_TTL_S", 600)
        if claim_ttl_s < 1:
            raise ConfigError(f"claim_ttl_s must be >= 1, got {claim_ttl_s}")
        worker_id = env.get("GAPI_WORKER_ID") or None
        flush_every = _int_env(env, "GAPI_FLUSH_EVERY", 500)
        if flush_every < 1:
            raise ConfigError(f"flush_every must be >= 1, got {flush_every}")
        max_attempts = _int_env(env, "GAPI_MAX_ATTEMPTS", 3)
        if max_attempts < 1:
            raise ConfigError(f"max_attempts must be >= 1, got {max_attempts}")
        webhook_interval_s = _float_env(env, "GAPI_WEBHOOK_INTERVAL_S", 15.0)
        if webhook_interval_s <= 0:
            raise ConfigError(f"webhook_interval_s must be > 0, got {webhook_interval_s}")

        breaker_fails = _int_env(env, "GAPI_BREAKER_FAILS", 5)
        if not 0 <= breaker_fails <= 1000:
            raise ConfigError(f"breaker_fails must be 0..1000, got {breaker_fails}")
        outage_backoff_max_s = _int_env(env, "GAPI_OUTAGE_BACKOFF_MAX_S", 900)
        if not 1 <= outage_backoff_max_s <= 86400:
            raise ConfigError(f"outage_backoff_max_s must be 1..86400, got {outage_backoff_max_s}")

        webhook_concurrency = _int_env(env, "GAPI_WEBHOOK_CONCURRENCY", 4)
        if not 1 <= webhook_concurrency <= 32:
            raise ConfigError(f"webhook_concurrency must be 1..32, got {webhook_concurrency}")

        if tenant_auth and require_auth:
            raise ConfigError(
                "GAPI_TENANT_AUTH=true and GAPI_REQUIRE_AUTH=true are mutually exclusive"
            )

        return cls(
            store_path=store_path,
            wal_root=wal_root,
            storage_root=storage_root,
            provider=provider,
            model=model,
            mock_mode=mock_mode,
            ollama_url=ollama_url,
            openrouter_key=openrouter_key,
            batch_size=batch_size,
            interval_s=interval_s,
            host=host,
            port=port,
            provider_only=provider_only,
            api_token=api_token,
            require_auth=require_auth,
            max_request_bytes=max_request_bytes,
            max_answer_chars=max_answer_chars,
            max_batch_items=max_batch_items,
            questions=questions,
            tenant_auth=tenant_auth,
            auth_skew_s=auth_skew_s,
            metrics_token=metrics_token,
            admin_token=admin_token,
            pause_file=pause_file,
            run_token_cap=run_token_cap,
            llm_concurrency=llm_concurrency,
            llm_max_rps=llm_max_rps,
            llm_max_tpm=llm_max_tpm,
            worker_fetch=worker_fetch,
            flush_every=flush_every,
            max_attempts=max_attempts,
            webhook_interval_s=webhook_interval_s,
            breaker_fails=breaker_fails,
            outage_backoff_max_s=outage_backoff_max_s,
            webhook_concurrency=webhook_concurrency,
            provider_fallback=provider_fallback,
            claim_ttl_s=claim_ttl_s,
            worker_id=worker_id,
            result_link_secret=result_link_secret,
            google_ai_studio_key=(env.get("GOOGLE_AI_STUDIO_API_KEY") or env.get("GEMINI_API_KEY") or None),
            deepseek_api_key=(env.get("DEEPSEEK_API_KEY") or None),
        )


def _int_env(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _bool_env(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if not raw:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def max_batch_items_from_env(env=None):
    """Read and validate GAPI_MAX_BATCH_ITEMS (1..10000, default 1000).

    Shared by Settings.from_env and the SubmissionBatch request validator so
    the batch cap has one source of truth.
    """
    if env is None:
        env = os.environ
    n = _int_env(env, "GAPI_MAX_BATCH_ITEMS", 1000)
    if not 1 <= n <= 10000:
        raise ConfigError(f"max_batch_items must be 1..10000, got {n}")
    return n
