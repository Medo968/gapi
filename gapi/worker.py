"""Phase 2 task 3 - hourly grader worker.

Reads pending submissions from a SubmissionStore, groups by question_id, runs
Pipeline.grade() per question, writes grades back via store.save_grade().

Dedup is per-run only: each Pipeline uses InMemoryCache by default. Identical
answers within the same hour's call share one LLM call (Pipeline.grade()
dedups before chunking). Cross-hour dedup needs a persistent CacheStore.

LLMFatalError propagates: the caller (cron) must alert and stop, not mark
everything review. This is the G2 contract end to end.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .cache import CacheStore
from .config import ConfigError, Settings
from .llm import (
    LLMClient,
    LLMFatalError,  # noqa: F401  (LLMFatalError re-exported)
    MockClient,
    OllamaClient,
    OpenRouterClient,
)
from .observability import configure_logging
from .pipeline import Pipeline, PipelineConfig
from .rubric import load_question
from .schema import Question
from .store import SubmissionStore, open_cache, open_store

logger = logging.getLogger("gapi.worker")


def _is_operational_error(exc: BaseException) -> bool:
    """True if exc is a psycopg OperationalError (connection lost / unreachable)."""
    try:
        import psycopg
    except ImportError:
        return False
    return isinstance(exc, psycopg.OperationalError)


@dataclass(frozen=True, slots=True)
class RunStats:
    questions: int = 0
    pending: int = 0
    graded: int = 0


def run_once(
    store: SubmissionStore,
    questions: dict[str, Question],
    client_factory: Callable[[Question], LLMClient],
    *,
    model: str,
    provider: str,
    batch_size: int = 20,
    cache: CacheStore | None = None,
) -> RunStats:
    """Grade one round of pending submissions.

    Returns RunStats. Raises LLMFatalError if the provider reports a
    configuration error (bad key, no credit, unknown model) - rows touched by
    that batch stay pending so they can be picked up after the key is fixed.
    """
    # P2-23: if store ping fails, reconnect before we start.
    if hasattr(store, "ping") and not store.ping():
        if hasattr(store, "reconnect"):
            logger.warning("worker: store ping failed; reconnecting")
            store.reconnect()
        else:
            logger.warning("worker: store ping failed; no reconnect support")

    grouped = store.pending_grouped()
    if not grouped:
        return RunStats()

    active_cache = cache if cache is not None else open_cache(store)

    n_questions = 0
    n_pending = 0
    n_graded = 0

    for qid, subs in grouped.items():
        question = questions.get(qid)
        if question is None:
            logger.warning(
                "worker: %d pending submission(s) for unknown question_id %r; skipping",
                len(subs), qid,
            )
            continue

        n_questions += 1
        n_pending += len(subs)

        client = client_factory(question)
        pipe = Pipeline(
            question, client,
            model=model, provider=provider,
            cache=active_cache,
            config=PipelineConfig(batch_size=batch_size),
        )
        try:
            pipe.grade(subs, on_grade=store.save_grade)
        except Exception as exc:
            if _is_operational_error(exc) and hasattr(store, "reconnect"):
                logger.warning(
                    "worker: OperationalError mid-batch (%s); reconnecting + retrying once",
                    exc,
                )
                store.reconnect()
                if cache is None:
                    active_cache = open_cache(store)
                pipe = Pipeline(
                    question, client,
                    model=model, provider=provider,
                    cache=active_cache,
                    config=PipelineConfig(batch_size=batch_size),
                )
                pipe.grade(subs, on_grade=store.save_grade)
            else:
                raise
        n_graded += len(subs)

    return RunStats(questions=n_questions, pending=n_pending, graded=n_graded)


def loop(
    store: SubmissionStore,
    questions: dict[str, Question],
    client_factory: Callable[[Question], LLMClient],
    *,
    model: str,
    provider: str,
    batch_size: int = 20,
    cache: CacheStore | None = None,
    interval_s: float = 3600.0,
    sleep: Callable[[float], None] = time.sleep,
    iterations: int | None = None,
) -> None:
    """Run run_once every interval_s seconds.

    iterations=None runs forever (production). iterations=N runs N rounds then
    returns (used by tests). Any exception from run_once (including
    LLMFatalError) propagates and ends the loop - do not silently retry a
    fatal provider error.
    """
    done = 0
    active_cache = cache if cache is not None else open_cache(store)
    while True:
        stats = run_once(
            store, questions, client_factory,
            model=model, provider=provider, batch_size=batch_size,
            cache=active_cache,
        )
        logger.info(
            "worker: questions=%d pending=%d graded=%d",
            stats.questions, stats.pending, stats.graded,
        )
        done += 1
        if iterations is not None and done >= iterations:
            return
        sleep(interval_s)


# ----------------------------------------------------- entry point (P2-14) --

def build_client(settings: Settings) -> LLMClient:
    """Build a client based on settings.provider.

    For openrouter, provider_only=(settings.provider_only,) is passed so the
    request body pins the provider (allow_fallbacks=False is the default).
    """
    if settings.provider == "mock":
        return MockClient(mode=settings.mock_mode)
    if settings.provider == "ollama":
        return OllamaClient(model=settings.model, base_url=settings.ollama_url)
    if settings.provider == "openrouter":
        return OpenRouterClient(
            api_key=settings.openrouter_key,
            model=settings.model,
            provider_only=(settings.provider_only,),
        )
    raise ValueError(f"unknown provider {settings.provider!r}")


def load_questions(path) -> dict[str, Question]:
    """Load one question from a JSON file, or all *.json from a directory.

    Raises ValueError on a missing path, an empty directory, or a duplicate
    question_id.
    """
    p = Path(path)
    if not p.exists():
        raise ValueError(f"questions path does not exist: {p}")
    if p.is_file():
        paths = [p]
    elif p.is_dir():
        paths = sorted(p.glob("*.json"))
        if not paths:
            raise ValueError(f"no question files in directory: {p}")
    else:
        raise ValueError(f"questions path is neither a file nor a directory: {p}")

    out: dict[str, Question] = {}
    for qpath in paths:
        q = load_question(qpath)
        if q.question_id in out:
            raise ValueError(f"duplicate question_id {q.question_id!r}")
        out[q.question_id] = q
    return out


def main(argv=None, env=None) -> int:
    """python -m gapi.worker entry point.

    Returns 0 on clean exit, 2 on a config / question-loading error, 3 on
    LLMFatalError (bad key, no credit, unknown model).
    """
    parser = argparse.ArgumentParser(
        prog="gapi.worker", description="GAPI hourly grader worker (Phase 2)",
    )
    parser.add_argument("--questions", required=True,
                        help="question JSON file or a directory of *.json")
    parser.add_argument("--once", action="store_true",
                        help="run one grading pass then exit (default: loop)")
    parser.add_argument("--log-level", default="INFO",
                        help="logging level name (default INFO)")
    args = parser.parse_args(argv)

    level = getattr(logging, args.log_level.upper(), logging.INFO)
    configure_logging(level=level)

    try:
        settings = Settings.from_env(env)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        questions = load_questions(args.questions)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    store = open_store(settings.store_path)
    try:
        loop(
            store, questions, lambda _question: build_client(settings),
            model=settings.model, provider=settings.provider,
            batch_size=settings.batch_size, interval_s=settings.interval_s,
            iterations=1 if args.once else None,
        )
    except LLMFatalError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        if _is_operational_error(exc):
            print(f"STORAGE FATAL: {exc}", file=sys.stderr)
            return 4
        raise
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
