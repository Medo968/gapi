"""Phase 2 task 13 - API entry point (python -m gapi.api).

Reads Settings from env, builds the FastAPI app around a SqliteStore with
migrations applied, wires WAL + auth + metrics, and starts uvicorn.

    python -m gapi.api                       # defaults: 127.0.0.1:8000
    GAPI_PORT=9000 python -m gapi.api        # env override
    python -m gapi.api --log-level DEBUG

No model calls happen in this process: ingest only.
"""

from __future__ import annotations

import argparse
import logging
import sys

import uvicorn
from fastapi import FastAPI

from ..config import ConfigError, Settings
from ..observability import Metrics, configure_logging
from ..store import open_store
from ..wal import replay_on_startup
from ..rubric import load_questions
from . import create_app


def build_app(settings: Settings) -> FastAPI:
    """Build the FastAPI app from Settings.

    Applies migrations on the SQLite store, wires the WAL (if wal_root is
    set), the bearer-token middleware (only when require_auth is true), and
    the /metrics endpoint. Attaches store/metrics/settings to app.state so
    tests and shutdown can reach them.
    """
    store = open_store(settings.store_path, per_thread=True)
    if settings.wal_root:
        replay_on_startup(settings.wal_root, store)
    metrics = Metrics()
    known_question_ids = None
    if settings.questions:
        known_question_ids = set(load_questions(settings.questions))
    app = create_app(
        store,
        wal_root=settings.wal_root,
        api_token=settings.api_token if settings.require_auth else None,
        metrics=metrics,
        max_request_bytes=settings.max_request_bytes,
        max_answer_chars=settings.max_answer_chars,
        known_question_ids=known_question_ids,
        tenant_auth=settings.tenant_auth,
        auth_skew_s=settings.auth_skew_s,
        metrics_token=settings.metrics_token,
        pause_file=settings.pause_file,
        admin_token=settings.admin_token,
        result_link_secret=settings.result_link_secret,
    )
    app.state.store = store
    app.state.metrics = metrics
    app.state.settings = settings
    return app


def create_app_from_env() -> FastAPI:
    """Factory entry point for multi-worker uvicorn."""
    settings = Settings.from_env()
    return build_app(settings)


def _uvicorn_workers_from_env(env=None) -> int:
    import os
    raw = (os.environ if env is None else env).get("GAPI_UVICORN_WORKERS", "1").strip()
    try:
        n = int(raw)
    except ValueError:
        return 1
    return max(1, n)


def main(argv=None, env=None) -> int:
    parser = argparse.ArgumentParser(
        prog="gapi.api", description="GAPI ingest API (Phase 2)",
    )
    parser.add_argument("--log-level", default="INFO",
                        help="logging level name (default INFO)")
    parser.add_argument("--workers", type=int, default=None,
                        help="uvicorn worker processes (default: GAPI_UVICORN_WORKERS or 1)")
    args = parser.parse_args(argv)

    level = getattr(logging, args.log_level.upper(), logging.INFO)
    configure_logging(level=level)

    try:
        settings = Settings.from_env(env)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    workers = args.workers if args.workers is not None else _uvicorn_workers_from_env(env)
    if workers > 1:
        uvicorn.run(
            "gapi.api.__main__:create_app_from_env",
            host=settings.host,
            port=settings.port,
            workers=workers,
            factory=True,
        )
        return 0

    app = build_app(settings)
    try:
        uvicorn.run(app, host=settings.host, port=settings.port)
    finally:
        app.state.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
