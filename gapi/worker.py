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

from .cache import CacheStore, InMemoryCache
from .cache_store import SqliteCacheStore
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
from .store import SqliteStore, SubmissionStore, apply_migrations

logger = logging.getLogger("gapi.worker")


@dataclass(frozen=True, slots=True)
class RunStats:
    questions: int = 0
    pending: int = 0
    graded: int = 0


def _default_cache(store: SubmissionStore) -> CacheStore:
    """Persistent cache if the store exposes a DB connection, else in-memory.

    SqliteStore has .conn; InMemorySubmissionStore does not. A PostgresStore
    would also expose .conn and get a SqliteCacheStore-equivalent for free
    if its adapter accepts the connection.
    """
    conn = getattr(store, "conn", None)
    if conn is not None:
        return SqliteCacheStore(conn)
    return InMemoryCache()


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
    grouped = store.pending_grouped()
    if not grouped:
        return RunStats()

    active_cache = cache if cache is not None else _default_cache(store)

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
        # Pipeline.grade dedups identical normalized answers before chunking,
        # so cross-submission duplicates in this hour share one LLM call.
        # on_grade is called once per submission as it finishes.
        pipe.grade(subs, on_grade=store.save_grade)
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
    active_cache = cache if cache is not None else _default_cache(store)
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
        return MockClient()
    if settings.provider == "ollama":
        return OllamaClient(model=settings.model)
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

    store = SqliteStore(settings.store_path)
    apply_migrations(store.conn)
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
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
