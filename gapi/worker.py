"""Phase 2 task 3 - long-running grader worker loop.

Reads pending submissions from a SubmissionStore, groups by question_id, runs
Pipeline.grade() per question, writes grades back via store.save_grade().

Dedup is per-pass only: each Pipeline uses InMemoryCache by default. Identical
answers within the same pass share one LLM call (Pipeline.grade() dedups
before chunking). Cross-pass dedup needs a persistent CacheStore.

LLMFatalError propagates: the supervisor must alert and stop, not mark
everything review. This is the G2 contract end to end.
"""

from __future__ import annotations

import json
import os

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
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
    ProviderUnavailable,
)
from .budget import Budget, BudgetExceeded
from .llm_gate import LLMGate
from .observability import configure_logging
from .pipeline import Paused, Pipeline, PipelineConfig
from .rubric import load_question, load_questions
from .schema import Question
from .store import SubmissionStore, open_cache, open_store
from .tenants import split_namespaced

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
    outage: bool = False
    paused: bool = False


class WorkerLockLost(RuntimeError):
    """The single-worker advisory lock was lost (another worker took over)."""


class GradeBuffer:
    """H8: batch grade writes. Flushes every flush_every grades, at each page
    end, and in a finally on any exception. Cache is flushed first, then grades.
    The buffer is cleared only after a successful save so a failed flush can be
    retried without losing grades.
    """

    def __init__(self, store, flush_every: int):
        self.store = store
        self.flush_every = max(1, int(flush_every))
        self._buf: list = []
        self.cache_flush = None      # set per page to Pipeline.flush_cache
        self.total = 0
        self.on_flush = None

    def add(self, grade) -> None:
        self._buf.append(grade)
        self.total += 1
        if len(self._buf) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self.cache_flush is not None:
            self.cache_flush()
        if not self._buf:
            return
        grades = self._buf
        self.store.save_grades(grades)
        self._buf = []
        if self.on_flush is not None:
            tids = {split_namespaced(g.submission_id)[0] for g in grades}
            self.on_flush(tids)


def _reacquire_lock(store) -> None:
    acquire = getattr(store, "try_acquire_worker_lock", None)
    if acquire is not None and not acquire():
        raise WorkerLockLost("worker lock lost after reconnect")


def _flush_buffer(buffer, store) -> None:
    """Flush grades; on a psycopg OperationalError reconnect + re-acquire the
    worker lock and retry the flush once (P2-23). Other errors propagate."""
    try:
        buffer.flush()
    except Exception as exc:
        if _is_operational_error(exc) and hasattr(store, "reconnect"):
            logger.warning(
                "worker: OperationalError on flush (%s); reconnecting + retrying once", exc,
            )
            store.reconnect()
            _reacquire_lock(store)
            buffer.flush()
        else:
            raise

def _emit_webhook_events(store, tenant_ids, paused):
    if not hasattr(store, "enqueue_webhook_event"):
        return
    now_iso = datetime.now(timezone.utc).isoformat()
    for tid in sorted(tenant_ids):
        if tid in paused:
            continue
        url = store.get_tenant_webhook(tid)
        if not url:
            continue
        payload = json.dumps({"event": "grades.available", "tenant_id": tid, "at": now_iso})
        store.enqueue_webhook_event(tid, payload, now_iso)

def run_once(
    store: SubmissionStore,
    questions: dict[str, Question],
    client_factory: Callable[[Question], LLMClient],
    *,
    model: str,
    provider: str,
    batch_size: int = 20,
    cache: CacheStore | None = None,
    max_answer_chars: int | None = None,
    concurrency: int = 1,
    worker_fetch: int = 20000,
    flush_every: int = 500,
    max_attempts: int = 3,
    pause_file: str | None = None,
    budget: Budget | None = None,
    breaker_fails: int = 0,
    injection_words: tuple[str, ...] = (),
) -> RunStats:
    """H8: grade pending submissions in keyset pages with batched writes.

    Walks pending_page forward per known question (sorted order), a fresh
    Pipeline per page, so a pass visits each row at most once. Transient
    llm_error rows stay pending and bump_attempts; at max_attempts they are
    saved as review with attempts_exhausted. Deterministic reviews are saved
    immediately. Raises LLMFatalError / BudgetExceeded / WorkerLockLost.
    """
    if hasattr(store, "ping") and not store.ping():
        if hasattr(store, "reconnect"):
            logger.warning("worker: store ping failed; reconnecting")
            store.reconnect()
            _reacquire_lock(store)
        else:
            logger.warning("worker: store ping failed; no reconnect support")

    active_cache = cache if cache is not None else open_cache(store)
    paused = list(store.paused_tenants()) if hasattr(store, "paused_tenants") else []
    buffer = GradeBuffer(store, flush_every)
    buffer.on_flush = lambda tids: _emit_webhook_events(store, tids, paused)
    pause_logged = False

    class PassState:
        def __init__(self):
            self.had_success = False
            self.consecutive_failures = 0

    pass_state = PassState()
    all_transient: list = []

    n_questions = 0
    n_pending = 0

    visited_qids: set[str] = set()

    from .router import routing_config_from_question

    for qid in sorted(questions):
        visited_qids.add(qid)
        question = questions[qid]
        client = None
        after_id = 0
        while True:
            if pause_file and os.path.exists(pause_file):
                if not pause_logged:
                    logger.warning("worker: pause file present; no new batches dispatched")
                    pause_logged = True
                break
            paused = list(store.paused_tenants()) if hasattr(store, "paused_tenants") else []
            page = store.pending_page(qid, limit=worker_fetch, after_id=after_id,
                                      exclude_tenants=paused)
            if not page:
                break
            if client is None:
                client = client_factory(question)
                n_questions += 1
            after_id = page[-1][0]
            subs = [sub for _, sub in page]
            n_pending += len(subs)

            pipe = Pipeline(
                question, client,
                model=model, provider=provider,
                cache=active_cache,
                config=PipelineConfig(batch_size=batch_size,
                                      max_answer_chars=max_answer_chars,
                                      concurrency=concurrency,
                                      breaker_fails=breaker_fails,
                                      pass_state=pass_state,
                                      routing=routing_config_from_question(question, injection_words=injection_words)),
                budget=budget,
                pause_check=(lambda: os.path.exists(pause_file)) if pause_file else None,
            )
            buffer.cache_flush = pipe.flush_cache
            transient: list = []
            handled_ids: set[str] = set()

            def on_grade(grade):
                handled_ids.add(grade.submission_id)
                if "llm_error" in grade.flags and "rejected_by_provider" not in grade.flags:
                    transient.append(grade)
                else:
                    buffer.add(grade)

            try:
                pipe.grade(subs, on_grade=on_grade)
            except ProviderUnavailable as exc:
                _flush_buffer(buffer, store)

                # R1: a breaker trip may be one poisoned batch, not an outage.
                # Probe one batch not tried this pass: another question first,
                # otherwise the newest unhandled rows of this page.
                probe_question = None
                probe_subs: list = []
                for other_qid in sorted(questions):
                    if other_qid == qid or other_qid in visited_qids:
                        continue
                    other_page = store.pending_page(other_qid, limit=batch_size,
                                                    after_id=0, exclude_tenants=paused)
                    if other_page:
                        probe_question = questions[other_qid]
                        probe_subs = [sub for _, sub in other_page[:batch_size]]
                        break
                if not probe_subs:
                    remaining = [sub for sub in subs
                                 if sub.submission_id not in handled_ids]
                    probe_subs = remaining[-batch_size:]
                    probe_question = question

                probe_ok = False
                probe_ids: set[str] = set()
                if probe_subs:
                    probe_client = client_factory(probe_question)
                    probe_pipe = Pipeline(
                        probe_question, probe_client,
                        model=model, provider=provider,
                        cache=active_cache,
                        config=PipelineConfig(batch_size=batch_size,
                                              max_answer_chars=max_answer_chars,
                                              concurrency=1,
                                              breaker_fails=1,
                                              routing=routing_config_from_question(
                                                  probe_question, injection_words=injection_words)),
                        budget=budget,
                        pause_check=(lambda: os.path.exists(pause_file)) if pause_file else None,
                    )
                    try:
                        probe_grades = probe_pipe.grade(probe_subs)
                        probe_ok = True
                    except ProviderUnavailable:
                        probe_ok = False
                    except Paused:
                        _flush_buffer(buffer, store)
                        return RunStats(questions=n_questions, pending=n_pending,
                                        graded=buffer.total, paused=True)
                    if probe_ok:
                        for grade in probe_grades:
                            if "llm_error" in grade.flags and "rejected_by_provider" not in grade.flags:
                                transient.append(grade)
                            else:
                                buffer.add(grade)
                    probe_ids = {sub.submission_id for sub in probe_subs}

                if not probe_ok:
                    logger.warning(
                        "worker: provider outage (%s); probe failed, stopping pass",
                        exc,
                    )
                    if transient:
                        all_transient.extend(transient)
                    if pass_state.had_success and all_transient:
                        ids = [g.submission_id for g in all_transient]
                        counts = store.bump_attempts(ids)
                        for g in all_transient:
                            n = counts.get(g.submission_id)
                            if n is None:
                                n = store.get_attempts(g.submission_id)
                            if n >= max_attempts:
                                buffer.add(g.model_copy(update={
                                    "flags": list(g.flags) + ["attempts_exhausted"],
                                }))
                        _flush_buffer(buffer, store)
                    return RunStats(questions=n_questions, pending=n_pending,
                                    graded=buffer.total, outage=True)

                # The probe succeeded: the provider is up. Failed rows are
                # transient for this pass; finish this page with the breaker
                # off so the remaining rows are still graded.
                pass_state.had_success = True
                cont_subs = [sub for sub in subs
                             if sub.submission_id not in handled_ids
                             and sub.submission_id not in probe_ids]
                if cont_subs:
                    cont_client = client_factory(question)
                    cont_pipe = Pipeline(
                        question, cont_client,
                        model=model, provider=provider,
                        cache=active_cache,
                        config=PipelineConfig(batch_size=batch_size,
                                              max_answer_chars=max_answer_chars,
                                              concurrency=concurrency,
                                              breaker_fails=0,
                                              pass_state=pass_state,
                                              routing=routing_config_from_question(
                                                  question, injection_words=injection_words)),
                        budget=budget,
                        pause_check=(lambda: os.path.exists(pause_file)) if pause_file else None,
                    )
                    buffer.cache_flush = cont_pipe.flush_cache

                    def on_cont_grade(grade):
                        if "llm_error" in grade.flags and "rejected_by_provider" not in grade.flags:
                            transient.append(grade)
                        else:
                            buffer.add(grade)

                    try:
                        cont_pipe.grade(cont_subs, on_grade=on_cont_grade)
                    except Paused:
                        _flush_buffer(buffer, store)
                        return RunStats(questions=n_questions, pending=n_pending,
                                        graded=buffer.total, paused=True)
                    except ProviderUnavailable:
                        pass
                if transient:
                    all_transient.extend(transient)
                _flush_buffer(buffer, store)
                continue
            except Paused:
                _flush_buffer(buffer, store)
                if not pause_logged:
                    logger.warning("worker: pause file present; stopping pass")
                    pause_logged = True
                return RunStats(questions=n_questions, pending=n_pending,
                                graded=buffer.total, paused=True)
            finally:
                _flush_buffer(buffer, store)

            if transient:
                all_transient.extend(transient)

    if all_transient:
        if pass_state.had_success:
            ids = [g.submission_id for g in all_transient]
            counts = store.bump_attempts(ids)
            for g in all_transient:
                n = counts.get(g.submission_id)
                if n is None:
                    n = store.get_attempts(g.submission_id)
                if n >= max_attempts:
                    buffer.add(g.model_copy(update={
                        "flags": list(g.flags) + ["attempts_exhausted"],
                    }))
            _flush_buffer(buffer, store)
        else:
            logger.warning("worker: %d transient grades with no success; treating as outage", len(all_transient))
            return RunStats(questions=n_questions, pending=n_pending,
                            graded=buffer.total, outage=True)

    # J6: only on an idle pass (no work for known questions) check for unknown
    # question ids via a cheap distinct-id query + per-id COUNT(*), instead of
    # loading up to worker_fetch full answers.
    if n_pending == 0 and hasattr(store, "pending_question_ids"):
        for qid in store.pending_question_ids():
            if qid not in questions:
                logger.warning(
                    "worker: %d pending submission(s) for unknown question_id %r; left pending",
                    store.count_pending(qid), qid,
                )

    return RunStats(questions=n_questions, pending=n_pending, graded=buffer.total)

def loop(
    store: SubmissionStore,
    questions: dict[str, Question],
    client_factory: Callable[[Question], LLMClient],
    *,
    model: str,
    provider: str,
    batch_size: int = 20,
    cache: CacheStore | None = None,
    max_answer_chars: int | None = None,
    concurrency: int = 1,
    worker_fetch: int = 20000,
    flush_every: int = 500,
    max_attempts: int = 3,
    interval_s: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    iterations: int | None = None,
    pause_file: str | None = None,
    budget: Budget | None = None,
    breaker_fails: int = 0,
    outage_backoff_max_s: float = 900.0,
    injection_words: tuple[str, ...] = (),
) -> None:
    """H8: after a pass that did work, run another immediately; only when a
    pass grades nothing (idle) sleep interval_s. iterations=N runs N passes.
    Exceptions (LLMFatalError / BudgetExceeded / WorkerLockLost) propagate.
    """
    done = 0
    k = 0
    active_cache = cache if cache is not None else open_cache(store)
    while True:
        stats = run_once(
            store, questions, client_factory,
            model=model, provider=provider, batch_size=batch_size,
            cache=active_cache, max_answer_chars=max_answer_chars,
            concurrency=concurrency, worker_fetch=worker_fetch,
            flush_every=flush_every, max_attempts=max_attempts,
            pause_file=pause_file,
            budget=budget,
            breaker_fails=breaker_fails,
            injection_words=injection_words,
        )
        logger.info(
            "worker: questions=%d pending=%d graded=%d",
            stats.questions, stats.pending, stats.graded,
        )
        done += 1
        if iterations is not None and done >= iterations:
            return
        if stats.outage:
            delay = min(interval_s * (2 ** k), outage_backoff_max_s)
            logger.warning("worker: outage backoff %.1fs (k=%d)", delay, k)
            sleep(delay)
            k += 1
        else:
            k = 0
            if stats.paused or stats.graded == 0:
                sleep(interval_s)

# ----------------------------------------------------- entry point (P2-14) --

def build_client(settings: Settings, gate=None) -> LLMClient:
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
            gate=gate,
        )
    raise ValueError(f"unknown provider {settings.provider!r}")


def main(argv=None, env=None) -> int:
    """python -m gapi.worker entry point.

    Returns 0 on clean exit, 2 on a config / question-loading error, 3 on
    LLMFatalError (bad key, no credit, unknown model).
    """
    parser = argparse.ArgumentParser(
        prog="gapi.worker", description="GAPI grader worker (long-running loop, Phase 2)",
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

    try:
        from .router import load_injection_words
        try:
            injection_words = load_injection_words()
        except (OSError, ValueError) as exc:
            print(f"ERROR: cannot load injection words: {exc}", file=sys.stderr)
            return 2
        if not injection_words:
            print("ERROR: injection words list is empty", file=sys.stderr)
            return 2
    except Exception as exc:
        print(f"ERROR: cannot load injection words: {exc}", file=sys.stderr)
        return 2

    gate = LLMGate(max_rps=settings.llm_max_rps, max_tpm=settings.llm_max_tpm)
    client = build_client(settings, gate=gate)
    budget = Budget(settings.run_token_cap)
    logger.info(
        "worker: llm concurrency=%d max_rps=%s max_tpm=%s (0 = unlimited)",
        settings.llm_concurrency, settings.llm_max_rps, settings.llm_max_tpm,
    )
    store = open_store(settings.store_path)
    try:
        acquire = getattr(store, "try_acquire_worker_lock", None)
        if acquire is not None and not acquire():
            print("LOCK: another worker is running", file=sys.stderr)
            return 6
        loop(
            store, questions, lambda _question: client,
            model=settings.model, provider=settings.provider,
            batch_size=settings.batch_size, interval_s=settings.interval_s,
            max_answer_chars=settings.max_answer_chars,
            concurrency=settings.llm_concurrency,
            worker_fetch=settings.worker_fetch, flush_every=settings.flush_every,
            max_attempts=settings.max_attempts, pause_file=settings.pause_file,
            iterations=1 if args.once else None,
            budget=budget,
            breaker_fails=settings.breaker_fails,
            outage_backoff_max_s=settings.outage_backoff_max_s,
            injection_words=injection_words,
        )
    except WorkerLockLost as exc:
        print(f"LOCK: {exc}", file=sys.stderr)
        return 6
    except BudgetExceeded as exc:
        print(f"BUDGET: {exc}", file=sys.stderr)
        return 5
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
        if hasattr(client, "close"):
            client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
