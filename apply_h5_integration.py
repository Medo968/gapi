import pathlib

def read(p):
    return pathlib.Path(p).read_bytes().decode("utf-8")

def write(p, s, crlf):
    pathlib.Path(p).write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))
    print(f"edited {p}")

# 1. gapi/config.py
p = "gapi/config.py"
s = read(p)
crlf = "\r\n" in s
s = s.replace("\r\n", "\n")

s = s.replace(
    "    max_request_bytes: int\n",
    "    max_request_bytes: int\n    pause_file: str | None = None\n    run_token_cap: int = 0\n"
)

s = s.replace(
    '        max_request_bytes = _int_env(env, "GAPI_MAX_REQUEST_BYTES", 10_000_000)\n        if max_request_bytes <= 0:\n            raise ConfigError(\n                f"max_request_bytes must be > 0, got {max_request_bytes}"\n            )\n\n        return cls(',
    '        max_request_bytes = _int_env(env, "GAPI_MAX_REQUEST_BYTES", 10_000_000)\n        if max_request_bytes <= 0:\n            raise ConfigError(\n                f"max_request_bytes must be > 0, got {max_request_bytes}"\n            )\n\n        pause_file = env.get("GAPI_PAUSE_FILE") or None\n        run_token_cap = _int_env(env, "GAPI_RUN_TOKEN_CAP", 0)\n        if run_token_cap < 0:\n            raise ConfigError(f"run_token_cap must be >= 0, got {run_token_cap}")\n\n        return cls('
)

s = s.replace(
    "            require_auth=require_auth,\n            max_request_bytes=max_request_bytes,\n        )",
    "            require_auth=require_auth,\n            max_request_bytes=max_request_bytes,\n            pause_file=pause_file,\n            run_token_cap=run_token_cap,\n        )"
)
write(p, s, crlf)

# 2. gapi/api/__init__.py
p = "gapi/api/__init__.py"
s = read(p)
crlf = "\r\n" in s
s = s.replace("\r\n", "\n")

s = s.replace(
    "def create_app(store: SubmissionStore, *, wal_root=None, api_token=None, metrics=None, max_request_bytes=None) -> FastAPI:",
    "def create_app(store: SubmissionStore, *, wal_root=None, api_token=None, metrics=None, max_request_bytes=None, pause_file=None) -> FastAPI:"
)

pause_middleware = """
    if pause_file is not None:
        @app.middleware("http")
        async def _check_pause_file(request, call_next):
            if request.method in ("POST", "PUT", "PATCH"):
                import os
                if os.path.exists(pause_file):
                    return JSONResponse(
                        {"detail": "global pause file present"},
                        status_code=503,
                        headers={"Retry-After": "60"},
                    )
            return await call_next(request)
"""
s = s.replace(
    '    app = FastAPI(title="GAPI ingest", version="0.1.0")\n',
    '    app = FastAPI(title="GAPI ingest", version="0.1.0")\n' + pause_middleware
)
write(p, s, crlf)

# 3. gapi/api/__main__.py
p = "gapi/api/__main__.py"
s = read(p)
crlf = "\r\n" in s
s = s.replace("\r\n", "\n")

s = s.replace(
    "        max_request_bytes=settings.max_request_bytes,\n    )",
    "        max_request_bytes=settings.max_request_bytes,\n        pause_file=settings.pause_file,\n    )"
)
write(p, s, crlf)

# 4. gapi/pipeline.py
p = "gapi/pipeline.py"
s = read(p)
crlf = "\r\n" in s
s = s.replace("\r\n", "\n")

s = s.replace(
    "        clock: Callable[[], datetime] | None = None,\n    ):",
    "        clock: Callable[[], datetime] | None = None,\n        budget: \"Budget | None\" = None,\n    ):"
)

s = s.replace(
    "        self.prompt_version = prompt_version\n        self._clock = clock or (lambda: datetime.now(timezone.utc))\n",
    "        self.prompt_version = prompt_version\n        self._clock = clock or (lambda: datetime.now(timezone.utc))\n        self.budget = budget\n"
)

s = s.replace(
    "        try:\n            reply = self.client.complete(payload)",
    "        if self.budget is not None and getattr(self.budget, 'cap', 0) > 0 and getattr(self.budget, 'used', 0) >= self.budget.cap:\n            from .budget import BudgetExceeded\n            raise BudgetExceeded(\"run token cap reached\")\n        try:\n            reply = self.client.complete(payload)\n            if self.budget is not None:\n                usage = getattr(reply, 'usage', None)\n                tokens = getattr(usage, 'total_tokens', 0) or 0\n                self.budget.record(tokens)"
)
write(p, s, crlf)

# 5. gapi/worker.py
p = "gapi/worker.py"
s = read(p)
crlf = "\r\n" in s
s = s.replace("\r\n", "\n")

s = s.replace(
    "from .llm import (\n    LLMClient,\n    LLMFatalError,  # noqa: F401  (LLMFatalError re-exported)\n    MockClient,\n    OllamaClient,\n    OpenRouterClient,\n)",
    "from .llm import (\n    LLMClient,\n    LLMFatalError,  # noqa: F401  (LLMFatalError re-exported)\n    MockClient,\n    OllamaClient,\n    OpenRouterClient,\n)\nfrom .budget import Budget, BudgetExceeded"
)

s = s.replace(
    "def run_once(\n    store: SubmissionStore,\n    questions: dict[str, Question],\n    client: LLMClient,\n    *,\n    batch_size: int = 20,\n    cache: CacheStore | None = None,\n    routing_config=None,\n) -> int:",
    "def run_once(\n    store: SubmissionStore,\n    questions: dict[str, Question],\n    client: LLMClient,\n    *,\n    batch_size: int = 20,\n    cache: CacheStore | None = None,\n    routing_config=None,\n    budget: Budget | None = None,\n) -> int:"
)

s = s.replace(
    "        pipe = Pipeline(\n            question=q,\n            client=client,\n            cache=cache,\n            routing_config=routing_config,\n            allow_small=(batch_size < 20),\n        )",
    "        pipe = Pipeline(\n            question=q,\n            client=client,\n            cache=cache,\n            routing_config=routing_config,\n            allow_small=(batch_size < 20),\n            budget=budget,\n        )"
)

s = s.replace(
    "def loop(\n    store: SubmissionStore,\n    questions: dict[str, Question],\n    client: LLMClient,\n    *,\n    model: str,\n    provider: str,\n    batch_size: int = 20,\n    cache: CacheStore | None = None,\n    routing_config=None,\n    interval_s: float = 3600.0,\n    sleep: Callable[[float], None] = time.sleep,\n    iterations: int | None = None,\n) -> None:",
    "def loop(\n    store: SubmissionStore,\n    questions: dict[str, Question],\n    client: LLMClient,\n    *,\n    model: str,\n    provider: str,\n    batch_size: int = 20,\n    cache: CacheStore | None = None,\n    routing_config=None,\n    interval_s: float = 3600.0,\n    sleep: Callable[[float], None] = time.sleep,\n    iterations: int | None = None,\n    budget: Budget | None = None,\n    pause_file: str | None = None,\n) -> None:"
)

s = s.replace(
    "    while True:\n        stats = run_once(",
    "    while True:\n        if pause_file and __import__('os').path.exists(pause_file):\n            logger.warning(\"global pause file present; skipping iteration\")\n            sleep(interval_s)\n            continue\n        stats = run_once("
)

s = s.replace(
    "            cache=cache,\n            routing_config=routing_config,\n            interval_s=interval_s,\n            sleep=sleep,\n            iterations=iterations,\n        )",
    "            cache=cache,\n            routing_config=routing_config,\n            interval_s=interval_s,\n            sleep=sleep,\n            iterations=iterations,\n            budget=budget,\n            pause_file=pause_file,\n        )"
)

s = s.replace(
    "    try:\n        loop(\n            store, questions, lambda _question: build_client(settings),\n            model=settings.model, provider=settings.provider,\n            batch_size=settings.batch_size, interval_s=settings.interval_s,\n            iterations=1 if args.once else None,\n        )\n    except LLMFatalError as exc:",
    "    budget = Budget(settings.run_token_cap) if settings.run_token_cap > 0 else None\n    try:\n        loop(\n            store, questions, lambda _question: build_client(settings),\n            model=settings.model, provider=settings.provider,\n            batch_size=settings.batch_size, interval_s=settings.interval_s,\n            iterations=1 if args.once else None,\n            budget=budget,\n            pause_file=settings.pause_file,\n        )\n    except BudgetExceeded as exc:\n        print(f\"BUDGET EXCEEDED: {exc}\", file=sys.stderr)\n        return 5\n    except LLMFatalError as exc:"
)
write(p, s, crlf)

print("H5 integration applied successfully")