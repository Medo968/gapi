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
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .cache import CacheStore
from .config import ConfigError, Settings
from .crypto import decrypt_secret
from .teachers import (
    find_essay_spec,
    find_objective_spec,
    grade_accepted_answer,
    grade_objective_question,
    maybe_enqueue_student_exam_webhook,
)
from .llm import (
    LLMClient,
    LLMError,
    LLMFatalError,  # noqa: F401  (LLMFatalError re-exported)
    MockClient,
    OllamaClient,
    OpenRouterClient,
    ProviderUnavailable,
    build_client as _llm_build_client,
)
from .budget import Budget, BudgetExceeded, ExamBudgetExceeded
from .llm_gate import LLMGate
from .observability import configure_logging
from .pipeline import Paused, Pipeline, PipelineConfig
from .prompts import build_payload
from .rubric import load_question, load_questions
from .schema import Question
from .store import SubmissionStore, open_cache, open_store
from .tenants import split_namespaced

CANARY_ANSWER = "canary ok"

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
    worker_fetch: int = 500,
    flush_every: int = 500,
    max_attempts: int = 3,
    pause_file: str | None = None,
    budget: Budget | None = None,
    breaker_fails: int = 0,
    injection_words: tuple[str, ...] = (),
    settings: Settings | None = None,
    gate=None,
    worker_id: str | None = None,
    claim_ttl_s: int = 600,
) -> RunStats:
    """H8: grade pending submissions in keyset pages with batched writes.

    Walks pending_page forward per known question (sorted order), a fresh
    Pipeline per page, so a pass visits each row at most once. Transient
    llm_error rows stay pending and bump_attempts; at max_attempts they are
    saved as review with attempts_exhausted. Deterministic reviews are saved
    immediately. Raises LLMFatalError / BudgetExceeded / WorkerLockLost.
    """
    active_worker_id = (
        worker_id
        or (settings.worker_id if settings is not None else None)
        or f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    if hasattr(store, "ping") and not store.ping():
        if hasattr(store, "reconnect"):
            logger.warning("worker: store ping failed; reconnecting")
            store.reconnect()
            _reacquire_lock(store)
        else:
            logger.warning("worker: store ping failed; no reconnect support")

    if hasattr(store, "is_global_paused") and store.is_global_paused():
        raise Paused("global pause")

    if hasattr(store, "expire_claims"):
        expired = store.expire_claims()
        if expired:
            logger.info("worker %s: expired %d stale claim(s)", active_worker_id, expired)

    active_cache = cache if cache is not None else open_cache(store)
    paused = list(store.paused_tenants()) if hasattr(store, "paused_tenants") else []
    paused_exam_boxes: set[tuple[str, str]] = (
        {(eb.tenant_id, eb.exam_id) for eb in store.list_exam_boxes() if eb.is_paused}
        if hasattr(store, "list_exam_boxes")
        else set()
    )
    buffer = GradeBuffer(store, flush_every)
    buffer.on_flush = lambda tids: _emit_webhook_events(store, tids, paused)
    pause_logged = False

    class PassState:
        def __init__(self):
            self.had_success = False
            self.consecutive_failures = 0

    pass_state = PassState()
    all_transient: list = []
    sub_meta: dict[str, tuple[str, str | None]] = {}
    graded_students: set[tuple[str, str, str]] = set()

    effective_settings = settings
    if effective_settings is not None and hasattr(store, "get_system_state"):
        raw_or = store.get_system_state("openrouter_api_key") or ""
        raw_gg = store.get_system_state("google_ai_studio_api_key") or ""
        raw_ds = store.get_system_state("deepseek_api_key") or ""
        dec_or = decrypt_secret(raw_or)
        dec_gg = decrypt_secret(raw_gg)
        dec_ds = decrypt_secret(raw_ds)
        updates = {}
        if dec_or:
            updates["openrouter_key"] = dec_or
        if dec_gg:
            updates["google_ai_studio_key"] = dec_gg
        if dec_ds:
            updates["deepseek_api_key"] = dec_ds
        if updates:
            effective_settings = replace(effective_settings, **updates)

    n_questions = 0
    n_pending = 0

    from .router import routing_config_from_question

    pause_check = (lambda: os.path.exists(pause_file)) if pause_file else None

    def _make_pipe(q: Question, cli: LLMClient, *, q_model, q_provider, q_breaker, eb, budget_eb, today: str) -> Pipeline:
        q_tenant = getattr(q, "tenant_id", "default")
        usage_hook = None
        usage_detail_hook = None
        if hasattr(store, "add_exam_token_usage"):
            def _record_detail(usage, _t=q_tenant, _e=q.exam_id, _d=today):
                total = int(getattr(usage, "total_tokens", 0) or 0)
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "cached_prompt_tokens", 0) or 0)
                ot = int(getattr(usage, "completion_tokens", 0) or 0)
                rt = int(getattr(usage, "reasoning_tokens", 0) or 0)
                if total == 0:
                    total = pt + ot + rt
                if total > 0 or pt > 0 or ct > 0 or ot > 0 or rt > 0:
                    store.add_exam_token_usage(
                        _t, _e, _d, total,
                        prompt_tokens=pt,
                        cached_prompt_tokens=ct,
                        completion_tokens=ot,
                        reasoning_tokens=rt,
                    )
            usage_detail_hook = _record_detail
        budget_check = None
        if budget_eb is not None and budget_eb.daily_token_budget > 0 and hasattr(store, "get_exam_token_usage"):
            cap = budget_eb.daily_token_budget
            budget_check = lambda _t=q_tenant, _e=q.exam_id, _d=today, _c=cap: store.get_exam_token_usage(_t, _e, _d) >= _c
        pipe = Pipeline(
            q, cli,
            model=q_model, provider=q_provider,
            cache=active_cache,
            exam_box=eb,
            config=PipelineConfig(batch_size=batch_size,
                                  max_answer_chars=max_answer_chars,
                                  concurrency=concurrency,
                                  breaker_fails=q_breaker,
                                  pass_state=pass_state,
                                  routing=routing_config_from_question(q, injection_words=injection_words)),
            budget=budget,
            pause_check=pause_check,
            usage_hook=usage_hook,
            usage_detail_hook=usage_detail_hook,
            budget_check=budget_check,
        )
        if hasattr(store, "get_system_state") and hasattr(store, "set_system_state"):
            def _persist_flagged_batch(entry: dict[str, Any], _store=store) -> None:
                import json as _json
                raw = _store.get_system_state("incomplete_batches_log")
                items: list[dict[str, Any]] = []
                if raw:
                    try:
                        parsed = _json.loads(raw)
                        if isinstance(parsed, list):
                            items = parsed
                    except Exception:
                        items = []
                items.append(dict(entry))
                _store.set_system_state("incomplete_batches_log", _json.dumps(items[-500:], ensure_ascii=False))
            pipe.on_flagged_batch = _persist_flagged_batch
        return pipe

    def _try_canary(q: Question, cli: LLMClient) -> bool:
        if pause_check is not None and pause_check():
            raise Paused("pause requested; stopping canary")
        payload = build_payload(q, [CANARY_ANSWER])
        if budget is not None and getattr(budget, "cap", 0) > 0 and getattr(budget, "used", 0) >= budget.cap:
            raise BudgetExceeded("run token cap reached")
        try:
            reply = cli.complete(payload)
        except LLMError:
            return False
        if budget is not None:
            usage = getattr(reply, "usage", None)
            tokens = getattr(usage, "total_tokens", 0) or 0
            budget.record(tokens)
        return True

    def _send_canary(current_qid: str, current_q: Question, current_cli: LLMClient) -> bool:
        if _try_canary(current_q, current_cli):
            return True
        for other_qid in sorted(questions):
            if other_qid != current_qid:
                other_q = questions[other_qid]
                return _try_canary(other_q, client_factory(other_q))
        return False

    def _bump_and_flush_exhausted() -> None:
        if pass_state.had_success and all_transient:
            ids = [g.submission_id for g in all_transient]
            counts = store.bump_attempts(ids)
            for g in all_transient:
                n = counts.get(g.submission_id)
                if n is None:
                    n = store.get_attempts(g.submission_id)
                if n >= max_attempts:
                    flags = list(g.flags)
                    if "attempts_exhausted" not in flags:
                        flags.append("attempts_exhausted")
                    if hasattr(store, "move_to_dead_letter"):
                        meta_qid, meta_tid = sub_meta.get(
                            g.submission_id,
                            ("", split_namespaced(g.submission_id)[0]),
                        )
                        store.move_to_dead_letter(
                            g.submission_id,
                            meta_qid,
                            meta_tid,
                            n,
                            flags,
                            "attempts_exhausted",
                        )
                    buffer.add(g.model_copy(update={
                        "status": "review",
                        "flags": flags,
                    }))
            _flush_buffer(buffer, store)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _auto_pause_exam(budget_eb, used_today: int) -> None:
        if budget_eb is None or not hasattr(store, "upsert_exam_box"):
            return
        logger.warning(
            "worker: exam %s/%s daily token budget exhausted (%d/%d); auto-pausing exam box",
            budget_eb.tenant_id, budget_eb.exam_id, used_today, budget_eb.daily_token_budget,
        )
        store.upsert_exam_box(
            budget_eb.model_copy(update={"is_paused": True, "tokens_used_today": used_today})
        )
        paused_exam_boxes.add((budget_eb.tenant_id, budget_eb.exam_id))

    dyn_provider = store.get_system_state("default_provider") if hasattr(store, "get_system_state") else None
    dyn_model = store.get_system_state("default_model") if hasattr(store, "get_system_state") else None
    pass_default_provider = dyn_provider or provider
    pass_default_model = dyn_model or model

    from .peak import should_defer_for_peak
    from .teachers import get_exam_definition, get_teacher_preferences

    _exam_def_cache: dict[tuple[str, str], Any] = {}
    _teacher_prefs_cache: dict[str, dict[str, Any] | None] = {}

    for qid in sorted(questions):
        question = questions[qid]
        q_tenant = getattr(question, "tenant_id", "default")
        if (q_tenant, question.exam_id) in paused_exam_boxes:
            logger.info(
                "worker: exam box %s/%s is paused; skipping question %s",
                q_tenant, question.exam_id, qid,
            )
            continue
        _ek = (q_tenant, question.exam_id)
        if _ek not in _exam_def_cache:
            _exam_def_cache[_ek] = get_exam_definition(store, q_tenant, question.exam_id)
        exam_def = _exam_def_cache[_ek]
        if exam_def is not None:
            if not exam_def.enabled:
                logger.info(
                    "worker: exam %s/%s is disabled (enabled=False); skipping question %s",
                    q_tenant, question.exam_id, qid,
                )
                continue
            teacher_use_peak = True
            if exam_def.teacher_id:
                if exam_def.teacher_id not in _teacher_prefs_cache:
                    _teacher_prefs_cache[exam_def.teacher_id] = get_teacher_preferences(store, exam_def.teacher_id)
                t_prefs = _teacher_prefs_cache[exam_def.teacher_id]
                if t_prefs is not None:
                    teacher_use_peak = bool(t_prefs.get("use_peak_time", True))
            defer_peak, resume_at = should_defer_for_peak(exam_def.use_peak_time, teacher_use_peak)
            if defer_peak:
                logger.info(
                    "worker: exam %s/%s deferred until off-peak (%s UTC); keeping question %s batched/pending",
                    q_tenant, question.exam_id, resume_at.isoformat() if resume_at else "later", qid,
                )
                continue
        eb = None
        if settings is not None and hasattr(store, "get_exam_box"):
            eb = store.get_exam_box(q_tenant, question.exam_id)
        budget_eb = eb if eb is not None else (
            store.get_exam_box(q_tenant, question.exam_id)
            if hasattr(store, "get_exam_box")
            else None
        )
        if budget_eb is not None and budget_eb.daily_token_budget > 0 and hasattr(store, "get_exam_token_usage"):
            used_today = store.get_exam_token_usage(q_tenant, question.exam_id, today)
            if used_today >= budget_eb.daily_token_budget:
                _auto_pause_exam(budget_eb, used_today)
                continue
        default_provider = pass_default_provider
        default_model = pass_default_model
        q_model = eb.model_slug if eb is not None else default_model
        q_provider = eb.provider_primary if eb is not None else default_provider
        q_breaker = eb.consecutive_errors_before_failover if eb is not None else breaker_fails
        failed_over = False
        client = None
        after_id = 0
        exam_budget_hit = False
        obj_spec = find_objective_spec(store, q_tenant, question.exam_id, qid)
        essay_spec = None if obj_spec is not None else find_essay_spec(store, q_tenant, question.exam_id, qid)
        while not exam_budget_hit:
            if pause_check is not None and pause_check():
                if not pause_logged:
                    logger.warning("worker: pause file present; no new batches dispatched")
                    pause_logged = True
                break
            paused = list(store.paused_tenants()) if hasattr(store, "paused_tenants") else []
            page = store.pending_page(qid, limit=worker_fetch, after_id=after_id,
                                      exclude_tenants=paused)
            if not page:
                break
            after_id = page[-1][0]
            claimed_ids: list[str] = []
            if hasattr(store, "claim_submissions"):
                page_ids = [sub.submission_id for _, sub in page]
                claimed_count = store.claim_submissions(page_ids, active_worker_id, claim_ttl_s)
                if claimed_count == 0:
                    continue
                if claimed_count < len(page_ids) and hasattr(store, "get_claimed_ids"):
                    mine = store.get_claimed_ids(page_ids, active_worker_id)
                    page = [(rid, sub) for rid, sub in page if sub.submission_id in mine]
                    if not page:
                        continue
                claimed_ids = [sub.submission_id for _, sub in page]
            subs = [sub for _, sub in page]
            for sub in subs:
                sub_meta[sub.submission_id] = (
                    sub.question_id,
                    split_namespaced(sub.submission_id)[0],
                )
            n_pending += len(subs)

            if obj_spec is not None:
                n_questions += 1
                try:
                    for sub in subs:
                        g = grade_objective_question(
                            obj_spec,
                            submission_id=sub.submission_id,
                            answer=sub.answer,
                            rubric_version=question.rubric_version,
                        )
                        buffer.add(g)
                        graded_students.add((q_tenant, question.exam_id, sub.student_id))
                finally:
                    _flush_buffer(buffer, store)
                    if claimed_ids and hasattr(store, "release_claims"):
                        store.release_claims(claimed_ids, active_worker_id)
                continue

            if essay_spec is not None and essay_spec.accepted_answers:
                unmatched = []
                for sub in subs:
                    g = grade_accepted_answer(
                        essay_spec,
                        submission_id=sub.submission_id,
                        answer=sub.answer,
                        rubric_version=question.rubric_version,
                    )
                    if g is not None:
                        buffer.add(g)
                        graded_students.add((q_tenant, question.exam_id, sub.student_id))
                    else:
                        unmatched.append(sub)
                if not unmatched:
                    n_questions += 1
                    _flush_buffer(buffer, store)
                    if claimed_ids and hasattr(store, "release_claims"):
                        store.release_claims(claimed_ids, active_worker_id)
                    continue
                subs = unmatched

            if client is None:
                if eb is not None:
                    client = build_client(effective_settings, provider=eb.provider_primary,
                                          model=eb.model_slug, gate=gate)
                elif effective_settings is not None and (dyn_provider or dyn_model):
                    client = build_client(effective_settings, provider=default_provider,
                                          model=default_model, gate=gate)
                else:
                    client = client_factory(question)
                n_questions += 1

            student_by_sub = {sub.submission_id: sub.student_id for sub in subs}
            transient: list = []
            handled_ids: set[str] = set()

            def on_grade(grade):
                handled_ids.add(grade.submission_id)
                if "llm_error" in grade.flags and "rejected_by_provider" not in grade.flags:
                    transient.append(grade)
                else:
                    buffer.add(grade)
                    sid = student_by_sub.get(grade.submission_id)
                    if sid:
                        graded_students.add((q_tenant, question.exam_id, sid))

            remaining = subs
            try:
                while remaining:
                    pipe = _make_pipe(
                        question, client,
                        q_model=q_model, q_provider=q_provider,
                        q_breaker=q_breaker, eb=eb,
                        budget_eb=budget_eb, today=today,
                    )
                    buffer.cache_flush = pipe.flush_cache
                    try:
                        pipe.grade(remaining, on_grade=on_grade)
                        remaining = []
                        hf = pipe.hash_forms_by_submission()
                        if hf and hasattr(store, "set_submission_hash_forms"):
                            store.set_submission_hash_forms(hf)
                    except ExamBudgetExceeded:
                        _flush_buffer(buffer, store)
                        used_today = (
                            store.get_exam_token_usage(q_tenant, question.exam_id, today)
                            if hasattr(store, "get_exam_token_usage")
                            else 0
                        )
                        _auto_pause_exam(budget_eb, used_today)
                        exam_budget_hit = True
                        break
                    except ProviderUnavailable as exc:
                        _flush_buffer(buffer, store)
                        fb = None
                        if effective_settings is not None and not failed_over:
                            if eb is not None and eb.provider_fallback:
                                fb = (eb.provider_fallback,
                                      eb.model_slug_fallback or eb.model_slug)
                            elif effective_settings.provider_fallback:
                                fb = (effective_settings.provider_fallback, effective_settings.model)
                        if fb is not None:
                            fb_provider, fb_model = fb
                            client = build_client(effective_settings, provider=fb_provider,
                                                  model=fb_model, gate=gate)
                            q_model, q_provider = fb_model, fb_provider
                            failed_over = True
                            pass_state.consecutive_failures = 0
                            remaining = [sub for sub in remaining
                                         if sub.submission_id not in handled_ids]
                            logger.warning("worker: question %s failing over to %s", qid, fb_provider)
                            continue
                        if not _send_canary(qid, question, client):
                            logger.warning(
                                "worker: provider outage (%s); canary failed, stopping pass",
                                exc,
                            )
                            # Multi-provider worker health is a follow-up if exam boxes override providers.
                            if hasattr(store, "upsert_provider_health"):
                                store.upsert_provider_health(
                                    provider=provider,
                                    breaker_state="open",
                                    consecutive_failures=pass_state.consecutive_failures,
                                    last_error_message=str(exc),
                                )
                            if transient:
                                all_transient.extend(transient)
                            _bump_and_flush_exhausted()
                            return RunStats(questions=n_questions, pending=n_pending,
                                            graded=buffer.total, outage=True)
                        # Canary succeeded: provider is up. Reset consecutive failures
                        # and continue the page with the breaker still on.
                        # Multi-provider worker health is a follow-up if exam boxes override providers.
                        if hasattr(store, "upsert_provider_health"):
                            store.upsert_provider_health(
                                provider=provider,
                                breaker_state="closed",
                                consecutive_failures=0,
                            )
                        pass_state.consecutive_failures = 0
                        pass_state.had_success = True
                        remaining = [sub for sub in remaining if sub.submission_id not in handled_ids]
            except Paused:
                _flush_buffer(buffer, store)
                if not pause_logged:
                    logger.warning("worker: pause file present; stopping pass")
                    pause_logged = True
                return RunStats(questions=n_questions, pending=n_pending,
                                graded=buffer.total, paused=True)
            finally:
                _flush_buffer(buffer, store)
                if claimed_ids and hasattr(store, "release_claims"):
                    store.release_claims(claimed_ids, active_worker_id)
            if not exam_budget_hit and budget_eb is not None and budget_eb.daily_token_budget > 0 and hasattr(store, "get_exam_token_usage"):
                used_today = store.get_exam_token_usage(q_tenant, question.exam_id, today)
                if used_today >= budget_eb.daily_token_budget:
                    _auto_pause_exam(budget_eb, used_today)
                    exam_budget_hit = True

            if transient:
                all_transient.extend(transient)

    if all_transient:
        if pass_state.had_success:
            _bump_and_flush_exhausted()
        else:
            logger.warning("worker: %d transient grades with no success; treating as outage", len(all_transient))
            return RunStats(questions=n_questions, pending=n_pending,
                            graded=buffer.total, outage=True)

    for tid, eid, sid in sorted(graded_students):
        if tid in paused:
            continue
        maybe_enqueue_student_exam_webhook(store, tid, eid, sid)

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
    worker_fetch: int = 500,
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
    settings: Settings | None = None,
    gate=None,
    worker_id: str | None = None,
    claim_ttl_s: int = 600,
) -> None:
    """H8: after a pass that did work, run another immediately; only when a
    pass grades nothing (idle) sleep interval_s. iterations=N runs N passes.
    Exceptions (LLMFatalError / BudgetExceeded / WorkerLockLost) propagate.
    """
    active_worker_id = (
        worker_id
        or (settings.worker_id if settings is not None else None)
        or f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    logger.info("worker: starting loop with worker_id=%s", active_worker_id)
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
            settings=settings,
            gate=gate,
            worker_id=active_worker_id,
            claim_ttl_s=claim_ttl_s,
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

def build_client(settings: Settings, *, provider=None, model=None, gate=None) -> LLMClient:
    """Task 7: delegate to the provider registry in gapi.llm (import compat)."""
    return _llm_build_client(settings, provider=provider, model=model, gate=gate)


def main(argv=None, env=None) -> int:
    """python -m gapi.worker entry point.

    Returns 0 on clean exit, 2 on a config / question-loading error, 3 on
    LLMFatalError (bad key, no credit, unknown model).
    """
    parser = argparse.ArgumentParser(
        prog="gapi.worker", description="GAPI grader worker (long-running loop, Phase 2)",
    )
    parser.add_argument("--questions", default=None,
                        help="question JSON file or a directory of *.json "
                             "(required unless --questions-from-store)")
    parser.add_argument("--questions-from-store", action="store_true",
                        help="load questions from the submission store instead of files")
    parser.add_argument("--once", action="store_true",
                        help="run one grading pass then exit (default: loop)")
    parser.add_argument("--multi-worker", action="store_true",
                        help="skip single-worker lock and rely on claim_submissions for horizontal scaling")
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

    if not args.questions_from_store and args.questions is None:
        print("ERROR: --questions or --questions-from-store is required", file=sys.stderr)
        return 2

    if not args.questions_from_store:
        try:
            questions = load_questions(args.questions)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    else:
        questions = None

    try:
        from .router import load_injection_words
        injection_words = load_injection_words()
    except (OSError, ValueError) as exc:
        print(f"ERROR: cannot load injection words: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: cannot load injection words: {exc}", file=sys.stderr)
        return 2
    if not injection_words:
        print("ERROR: injection words list is empty", file=sys.stderr)
        return 2

    gate = LLMGate(max_rps=settings.llm_max_rps, max_tpm=settings.llm_max_tpm)
    client = build_client(settings, gate=gate)
    budget = Budget(settings.run_token_cap)
    logger.info(
        "worker: llm concurrency=%d max_rps=%s max_tpm=%s (0 = unlimited)",
        settings.llm_concurrency, settings.llm_max_rps, settings.llm_max_tpm,
    )
    store = open_store(settings.store_path)
    if args.questions_from_store:
        try:
            from .registration import load_questions_from_store
            questions = load_questions_from_store(store)
        except Exception as exc:
            print(f"ERROR: cannot load questions from store: {exc}", file=sys.stderr)
            store.close()
            return 2
    try:
        multi_worker = args.multi_worker or (env or os.environ).get(
            "GAPI_MULTI_WORKER", ""
        ).strip().lower() in ("1", "true", "yes")
        if not multi_worker:
            acquire = getattr(store, "try_acquire_worker_lock", None)
            if acquire is not None and not acquire():
                print("LOCK: another worker is running", file=sys.stderr)
                return 6
        else:
            logger.info("worker: multi-worker mode enabled (skipping single-worker lock)")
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
            settings=settings,
            gate=gate,
            worker_id=settings.worker_id,
            claim_ttl_s=settings.claim_ttl_s,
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
