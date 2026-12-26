"""Grading pipeline (T8): dedup, batching, one retry, review, teacher override.

Tier ladder (INTERPRETATION - section 3 only pins tier 3):
    0  resolved without a model call: cache hit, deterministic zero, override
    1  graded by the model on the first attempt
    2  graded by the model on the retry attempt
    3  still failing after one retry -> status="review"

Identity safety: a cached or deduplicated Grade carries the submission_id that
produced it. Every emitted grade goes through restamp(), so no submission ever
receives another submission's id. Student ids never leave this module: only
normalized answer text is handed to prompts.

Teacher overrides are authoritative: they update every emitted grade sharing the
key, refresh the cache, apply to later runs, and log who / when / why.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

from .budget import BudgetExceeded, ExamBudgetExceeded
from .cache import CacheStore, InMemoryCache, restamp
from .hashing import question_cache_key
from .llm import LLMClient, LLMError, LLMFatalError, LLMReply, ProviderUnavailable
from .normalize import normalize
from .parser import parse_reply
from .prompts import PROMPT_VERSION, build_payload_with_tag
from .router import RoutingConfig, route
from .scoring import awarded_items, forced_zero_reason, reason_text, score_answer, score_items
from .schema import Grade, Question, Submission

logger = logging.getLogger("gapi.pipeline")


class Paused(Exception):
    """J5: raised when pause_check() returns True before a batch dispatch.
    Plain Exception (not LLMError): the worker catches it, saves graded rows,
    leaves the rest pending, and ends the pass with paused=True."""
    pass


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    batch_size: int = 20
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    allow_small: bool = False
    max_answer_chars: int | None = None
    concurrency: int = 1
    breaker_fails: int = 0
    pass_state: Any = None
    shuffle_seed: int | None = None

    def __post_init__(self):
        if not 0 <= self.breaker_fails <= 1000:
            raise ValueError("breaker_fails must be between 0 and 1000")
        if not 1 <= self.concurrency <= 64:
            raise ValueError("concurrency must be between 1 and 64")
        if self.allow_small:
            if not 1 <= self.batch_size <= 50:
                raise ValueError("batch_size must be between 1 and 50")
        else:
            if not 20 <= self.batch_size <= 50:
                raise ValueError("batch_size must be between 20 and 50")


def _chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


class Pipeline:
    def __init__(
        self,
        question: Question,
        client: LLMClient,
        *,
        model: str,
        provider: str,
        cache: CacheStore | None = None,
        config: PipelineConfig | None = None,
        prompt_version: str = PROMPT_VERSION,
        clock: Callable[[], datetime] | None = None,
        budget: "Budget | None" = None,
        pause_check: Callable[[], bool] | None = None,
        exam_box: Any = None,
        config_source_map: dict[str, str] | None = None,
        usage_hook: Callable[[int], None] | None = None,
        usage_detail_hook: Callable[[Any], None] | None = None,
        budget_check: Callable[[], bool] | None = None,
    ):
        if not model or not provider:
            raise ValueError("model and provider are required for cache keying")
        self.question = question
        self.client = client
        self.model = model
        self.provider = provider
        self.cache = cache if cache is not None else InMemoryCache()
        self.config = config if config is not None else PipelineConfig()
        self.prompt_version = prompt_version
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.budget = budget
        self._pause_check = pause_check
        self.exam_box = exam_box
        self.config_source_map = dict(config_source_map) if config_source_map else {}
        self._usage_hook = usage_hook
        self._usage_detail_hook = usage_detail_hook
        self._budget_check = budget_check
        self._breaker_tripped = False

        self.calls = 0
        self.retry_calls = 0
        self.flagged_batches: list[dict] = []
        self._grades: dict[str, Grade] = {}
        self._key_of: dict[str, str] = {}
        self._hash_of: dict[str, str] = {}
        self._overrides: dict[str, tuple[str, ...]] = {}
        self._override_log: list[dict] = []
        self._unique_keys = 0
        self._cache_buf: list = []
        self.pass_state = self.config.pass_state
        if self.pass_state is None:
            class _Dummy:
                consecutive_failures = 0
                had_success = False
            self.pass_state = _Dummy()
        
        self._consecutive_failures = 0
        self._rng = (
            random.Random(self.config.shuffle_seed)
            if self.config.shuffle_seed is not None
            else random.SystemRandom()
        )

    # -- helpers -------------------------------------------------------------
    def _shuffle_batch(self, items: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
        shuffled = list(items)
        self._rng.shuffle(shuffled)
        return shuffled
    def _effective_scope(self) -> str | None:
        if self.exam_box is None:
            return None
        return self.exam_box.effective_cache_scope_value()

    def _effective_batch_size(self) -> int:
        if self.exam_box is not None:
            return self.exam_box.batch_size
        return self.config.batch_size

    def _effective_calibration_limit(self) -> int | None:
        if self.exam_box is None:
            return None
        return self.exam_box.effective_calibration_limit()

    def hash_forms_by_submission(self) -> dict[str, str]:
        """Return {submission_id: hash_form} for every submission graded in
        this pipeline session. Only includes submissions actually processed
        (matches self._grades keys)."""
        out = {}
        for sid, key in self._key_of.items():
            if sid in self._grades and key in self._hash_of:
                out[sid] = self._hash_of[key]
        return out

    def hash_forms_by_submission(self) -> dict[str, str]:
        """Return {submission_id: hash_form} for every submission graded in
        this pipeline session. Only includes submissions actually processed
        (matches self._grades keys)."""
        out = {}
        for sid, key in self._key_of.items():
            if sid in self._grades and key in self._hash_of:
                out[sid] = self._hash_of[key]
        return out

    def _key(self, hash_form: str) -> str:
        return question_cache_key(
            self.question, hash_form,
            model=self.model, provider=self.provider, prompt_version=self.prompt_version,
            scope=self._effective_scope(),
        )

    def _grade_from_items(
        self, submission_id: str, grader_form: str, item_ids, *, tier: int,
        reply: LLMReply | None = None, low_confidence: bool = False,
        validation_failed: bool = False, extra_flags: Sequence[str] = (),
    ) -> Grade:
        """Build a Grade with the given provisional tier. After routing, if
        status == 'review', the caller must set tier = 3."""
        result = score_answer(self.question, grader_form, item_ids)
        status, flags = route(
            self.question, grader_form, result.score,
            low_confidence=low_confidence, validation_failed=validation_failed,
            config=self.config.routing,
        )
        all_flags = list(flags) + list(extra_flags)
        if result.forced_zero:
            all_flags.append(result.forced_zero)
        # C4: tier 3 if status == "review", otherwise keep the provisional tier.
        final_tier = 3 if status == "review" else tier
        return Grade(
            submission_id=submission_id,
            item_ids=list(result.item_ids),
            score=result.score,
            max_score=result.max_score,
            reason=result.reason,
            tier=final_tier,
            status=status,
            flags=all_flags,
            model=reply.model if reply else "local",
            provider=reply.provider if reply else "local",
            prompt_version=self.prompt_version,
            rubric_version=self.question.rubric_version,
        )

    def _store(self, key: str, hash_form: str, grade: Grade) -> None:
        if grade.status == "auto":
            self._cache_buf.append((key, hash_form, grade))

    def flush_cache(self) -> None:
        """H8: write buffered cache rows in one batch (put_many when available)."""
        if not self._cache_buf:
            return
        items, self._cache_buf = self._cache_buf, []
        put_many = getattr(self.cache, "put_many", None)
        if put_many is not None:
            put_many(items)
        else:
            for key, hash_form, grade in items:
                self.cache.put(key, hash_form, grade)

    # -- batching ------------------------------------------------------------
    def _prepare_payload(self, items: list[tuple[str, str, str]]) -> str:
        """Build the prompt and enforce the run token cap (calling thread)."""
        payload, _tag = build_payload_with_tag(
            self.question,
            [g for _, g, _ in items],
            calibration_limit=self._effective_calibration_limit(),
        )
        if self.budget is not None and getattr(self.budget, 'cap', 0) > 0 and getattr(self.budget, 'used', 0) >= self.budget.cap:
            raise BudgetExceeded("run token cap reached")
        if self._budget_check is not None and self._budget_check():
            raise ExamBudgetExceeded("exam daily token budget exhausted")
        return payload

    def _record_usage(self, reply) -> None:
        usage = getattr(reply, 'usage', None)
        tokens = getattr(usage, 'total_tokens', 0) or 0
        if self.budget is not None:
            self.budget.record(tokens)
        if self._usage_detail_hook is not None and usage is not None:
            self._usage_detail_hook(usage)
        elif self._usage_hook is not None and tokens > 0:
            self._usage_hook(tokens)

    def _complete_only(self, payload: str) -> LLMReply:
        """The ONLY code that runs in a pool thread: the network call itself."""
        return self.client.complete(payload)

    def _process_error(self, items, results, attempt, exc, enqueue) -> None:
        """Handle an LLMError in the calling thread. enqueue(items, attempt)
        resubmits work: serial path recurses, concurrent path uses the pool."""
        if exc.status in (400, 413, 422):
            if len(items) > 1:
                mid = len(items) // 2
                enqueue(items[:mid], 1)
                enqueue(items[mid:], 1)
                return
            key, grader, _ = items[0]
            grade = self._grade_from_items("PENDING", grader, (), tier=3, reply=None)
            results[key] = grade.model_copy(update={
                "status": "review",
                "tier": 3,
                "flags": list(grade.flags) + ["rejected_by_provider"],
            })
            return
        self.pass_state.consecutive_failures += 1
        self._consecutive_failures = self.pass_state.consecutive_failures
        if (self.config.breaker_fails > 0
                and self.pass_state.consecutive_failures >= self.config.breaker_fails):
            # R1: record the batch that tripped the breaker as transient so the
            # worker can count it, then signal the breaker trip.
            for key, grader, _ in items:
                grade = self._grade_from_items("PENDING", grader, (), tier=3, reply=None)
                results[key] = grade.model_copy(update={
                    "status": "review",
                    "tier": 3,
                    "flags": list(grade.flags) + ["llm_error"],
                })
            self._breaker_tripped = True
            return
        logger.error("LLM call failed (attempt %d/%d): %s", attempt, 2, exc)
        if attempt == 1:
            self.retry_calls += 1
            enqueue(items, 2)
            return
        for key, grader, _ in items:
            grade = self._grade_from_items("PENDING", grader, (), tier=3, reply=None)
            results[key] = grade.model_copy(update={
                "status": "review",
                "flags": list(grade.flags) + ["llm_error", "retry_exhausted"],
            })

    def _process_reply(self, items, results, attempt, reply, enqueue) -> None:
        """All parsing, grading and caching happen here, in the calling thread."""
        self.calls += 1
        self.pass_state.consecutive_failures = 0
        self._consecutive_failures = 0
        self.pass_state.had_success = True
        if reply.truncated:
            if attempt == 1:
                self.retry_calls += 1
                logger.info("truncated reply; retrying %d answer(s)", len(items))
                enqueue(items, 2)
                return
            for key, grader, _ in items:
                grade = self._grade_from_items("PENDING", grader, (), tier=3, reply=reply)
                results[key] = grade.model_copy(update={
                    "status": "review",
                    "tier": 3,
                    "flags": list(grade.flags) + ["truncated"],
                })
            return
        parsed = parse_reply(reply.text, self.question, len(items))
        tier = 2  # C4: LLM graded is tier 2; the "retried" flag marks retries

        in_count = len(items)
        out_count = len(parsed.items)
        incomplete = (in_count != out_count) or bool(parsed.dirty) or bool(parsed.invalid_indices)
        if incomplete:
            missing_indices = sorted(i for i in range(1, in_count + 1) if i not in parsed.items)
            action = "requeued" if (parsed.retry and attempt == 1) else ("review" if parsed.retry else "flagged")
            flag_entry = {
                "exam_id": getattr(self.exam_box, "exam_id", None) if self.exam_box is not None else None,
                "question_id": self.question.question_id,
                "expected_count": in_count,
                "received_count": out_count,
                "missing_indices": missing_indices,
                "invalid_indices": sorted(parsed.invalid_indices),
                "dirty": bool(parsed.dirty),
                "attempt": attempt,
                "action": action,
            }
            self.flagged_batches.append(flag_entry)
            cb = getattr(self, "on_flagged_batch", None)
            if cb is not None:
                try:
                    cb(flag_entry)
                except Exception:
                    logger.warning("on_flagged_batch callback failed", exc_info=True)
            logger.warning(
                "incomplete batch flagged: q=%s in=%d out=%d missing=%s invalid=%s dirty=%s attempt=%d action=%s",
                self.question.question_id, in_count, out_count, missing_indices,
                sorted(parsed.invalid_indices), bool(parsed.dirty), attempt, action,
            )

        for index, (key, grader, hash_form) in enumerate(items, start=1):
            if index not in parsed.items:
                continue
            extra = ["retried"] if attempt > 1 else ()
            grade = self._grade_from_items(
                "PENDING", grader, parsed.items[index], tier=tier, reply=reply,
                low_confidence=index in parsed.low_confidence,
                extra_flags=extra,
            )
            results[key] = grade
            self._store(key, hash_form, grade)

        if not parsed.retry:
            return

        retry_items = [items[i - 1] for i in parsed.retry]
        if attempt == 1:
            self.retry_calls += 1
            logger.info("retrying %d answer(s) in a new batch (dirty=%s)", len(retry_items), parsed.dirty)
            enqueue(retry_items, 2)
            return

        for key, grader, _ in retry_items:
            results[key] = self._grade_from_items(
                "PENDING", grader, (), tier=3, reply=reply,
                validation_failed=True, extra_flags=("retry_exhausted", "incomplete_batch"),
            )

    def _run_batch(self, items: list[tuple[str, str, str]], results: dict[str, Grade], attempt: int) -> None:
        """Serial path (concurrency=1): exactly the old recursive behaviour."""
        if self._pause_check is not None and self._pause_check():
            raise Paused("pause requested; stopping dispatch")
        items = self._shuffle_batch(items)
        payload = self._prepare_payload(items)
        try:
            reply = self.client.complete(payload)
            self._record_usage(reply)
        except LLMFatalError:
            raise
        except LLMError as exc:
            self._process_error(items, results, attempt, exc,
                                lambda it, at: self._run_batch(it, results, at))
            return
        self._process_reply(items, results, attempt, reply,
                            lambda it, at: self._run_batch(it, results, at))

    def _run_concurrent(self, pending, results, emit_for_key) -> None:
        """H7: at most config.concurrency calls in flight. Pool threads run
        ONLY client.complete(payload); parsing, grading, caching, retries,
        bisection and on_grade all run here in the calling thread, so the
        database connection is never used from a pool thread.

        Fatal stop: on LLMFatalError or BudgetExceeded we stop submitting,
        shutdown(wait=True, cancel_futures=True), discard the results of calls
        still in flight and re-raise. Bounded waste: at most `concurrency`
        in-flight batches are thrown away; their rows stay pending and are
        regraded later. Grades already handled for fully finished chunks stay
        saved (emitted); a partially finished chunk is not emitted, exactly
        like the serial path when a fatal raises mid-chunk.
        """
        concurrency = self.config.concurrency
        chunks = list(_chunks(pending, self._effective_batch_size()))
        queue: deque = deque((i, chunk, 1) for i, chunk in enumerate(chunks))
        outstanding = {i: 1 for i in range(len(chunks))}
        inflight: dict = {}
        fatal: BaseException | None = None
        paused = False

        def enqueue(root: int):
            def _enq(items, attempt):
                queue.append((root, items, attempt))
                outstanding[root] += 1
            return _enq

        pool = ThreadPoolExecutor(max_workers=concurrency)
        try:
            while (fatal is None and not self._breaker_tripped
                   and (queue or inflight)):
                while not paused and queue and len(inflight) < concurrency:
                    if self._pause_check is not None and self._pause_check():
                        paused = True
                        break
                    root, items, attempt = queue.popleft()
                    items = self._shuffle_batch(items)
                    try:
                        payload = self._prepare_payload(items)
                    except BudgetExceeded as exc:
                        fatal = exc
                        break
                    fut = pool.submit(self._complete_only, payload)
                    inflight[fut] = (root, items, attempt)
                if fatal is not None or not inflight:
                    break
                done, _ = wait(set(inflight), return_when=FIRST_COMPLETED)
                for fut in done:
                    root, items, attempt = inflight.pop(fut)
                    exc = fut.exception()
                    if exc is not None:
                        if isinstance(exc, (LLMFatalError, BudgetExceeded)):
                            fatal = exc
                            break
                        if isinstance(exc, LLMError):
                            self._process_error(items, results, attempt, exc, enqueue(root))
                        else:
                            fatal = exc
                            break
                    else:
                        reply = fut.result()
                        self._record_usage(reply)
                        self._process_reply(items, results, attempt, reply, enqueue(root))
                    outstanding[root] -= 1
                    if outstanding[root] == 0:
                        for key, _, _ in chunks[root]:
                            emit_for_key(key)
                    if self._breaker_tripped:
                        break
                    if fatal is not None:
                        break
        finally:
            # K2: finish in-flight calls and keep their successful results before raising
            for fut in list(inflight.keys()):
                root, items, attempt = inflight.pop(fut)
                try:
                    exc = fut.exception()
                    if exc is None:
                        reply = fut.result()
                        self._record_usage(reply)
                        self._process_reply(items, results, attempt, reply, enqueue(root))
                except Exception as proc_exc:
                    logger.exception("pipeline: reply processing failed: %s: %s", type(proc_exc).__name__, proc_exc)
                    fatal = proc_exc
                    break
                outstanding[root] -= 1
                if outstanding[root] == 0:
                    for key, _, _ in chunks[root]:
                        emit_for_key(key)
            pool.shutdown(wait=True, cancel_futures=False)
        if self._breaker_tripped:
            raise ProviderUnavailable(
                f"breaker tripped after {self._consecutive_failures} consecutive failures"
            )
        if fatal is not None:
            raise fatal
        if paused:
            raise Paused("pause requested; stopping dispatch")

    # -- public --------------------------------------------------------------
    def grade(self, submissions: Sequence[Submission], on_grade: Callable[[Grade], None] | None = None) -> list[Grade]:
        try:
            return self._grade_inner(submissions, on_grade)
        finally:
            self.flush_cache()

    def _grade_inner(self, submissions: Sequence[Submission], on_grade: Callable[[Grade], None] | None = None) -> list[Grade]:
        if not submissions:
            return []
        self.pass_state = self.config.pass_state
        if self.pass_state is None:
            class _Dummy:
                consecutive_failures = 0
                had_success = False
            self.pass_state = _Dummy()
        
        self._consecutive_failures = 0
        self._breaker_tripped = False

        seen_ids: set[str] = set()
        entries: list[tuple[Submission, str, str, str]] = []
        for sub in submissions:
            if sub.question_id != self.question.question_id:
                raise ValueError(f"submission {sub.submission_id} has a different question_id")
            if sub.submission_id in seen_ids:
                raise ValueError(f"duplicate submission_id: {sub.submission_id}")
            seen_ids.add(sub.submission_id)
            grader, hash_form = normalize(
                sub.answer,
                self.question,
                unify_taa_marbuta_in_hash=(
                    self.exam_box.unify_taa_marbuta_in_hash if self.exam_box is not None else False
                ),
                subject_mode=(
                    self.exam_box.subject_mode if self.exam_box is not None else None
                ),
            )
            key = self._key(hash_form)
            self._hash_of[key] = hash_form
            entries.append((sub, grader, hash_form, key))

        reps: dict[str, tuple[Submission, str, str, str]] = {}
        subs_by_key: dict[str, list[Submission]] = {}
        for sub, _, _, key in entries:
            subs_by_key.setdefault(key, []).append(sub)
        for entry in entries:
            reps.setdefault(entry[3], entry)
        self._unique_keys = len(reps)

        results: dict[str, Grade] = {}
        pending: list[tuple[str, str, str]] = []

        def emit_for_key(key: str) -> None:
            if on_grade is None or key not in results:
                return
            for sub in subs_by_key[key]:
                on_grade(restamp(results[key], sub.submission_id))

        # Phase 1: resolve cache hits, overrides, and forced zeros
        for key, (sub, grader, hash_form, _) in reps.items():
            if key in self._overrides:
                grade = self._override_grade(key, self._overrides[key])
                if grade.status == "review":
                    grade = grade.model_copy(update={"tier": 3})
                results[key] = grade
                emit_for_key(key)
                continue
            cached = self.cache.get(key, hash_form)
            if cached is not None:
                status, route_flags = route(
                    self.question, grader, cached.score,
                    low_confidence="low_confidence" in cached.flags,
                    validation_failed="validation_failed" in cached.flags,
                    config=self.config.routing,
                )
                routing_flags_set = {"injection", "forged_reply", "near_pass_mark", "unusual_length", "low_confidence", "validation_failed"}
                base_flags = [f for f in cached.flags if f not in routing_flags_set]
                new_flags = base_flags + list(route_flags)
                if "cache_hit" not in new_flags:
                    new_flags.append("cache_hit")
                results[key] = cached.model_copy(
                    update={"status": status, "flags": new_flags, "tier": 0}
                )
                if status == "review":
                    results[key] = results[key].model_copy(update={"tier": 3})
                emit_for_key(key)
                continue
            if forced_zero_reason(self.question, grader) is not None:
                grade = self._grade_from_items("PENDING", grader, (), tier=1)
                results[key] = grade
                self._store(key, hash_form, grade)
                emit_for_key(key)
                continue
            if (self.config.max_answer_chars is not None
                    and len(grader) > self.config.max_answer_chars):
                # H2: an oversized grader form never reaches the model. It is a
                # deterministic review (tier 3, zero, empty items, flag too_long)
                # and is never cached. on_grade still fires via emit_for_key.
                grade = Grade(
                    submission_id="PENDING", item_ids=[], score=0.0,
                    max_score=self.question.max_score,
                    reason="answer exceeds the configured length cap",
                    tier=3, status="review", flags=["too_long"],
                    model="local", provider="local",
                    prompt_version=self.prompt_version,
                    rubric_version=self.question.rubric_version,
                )
                results[key] = grade
                emit_for_key(key)
                continue
            pending.append((key, grader, hash_form))

        # Phase 2: batch the pending items, emit per-chunk as soon as known
        if self.config.concurrency == 1:
            for chunk in _chunks(pending, self._effective_batch_size()):
                self._run_batch(chunk, results, attempt=1)
                for key, _, _ in chunk:
                    emit_for_key(key)
                if self._breaker_tripped:
                    raise ProviderUnavailable(
                        f"breaker tripped after {self._consecutive_failures} consecutive failures"
                    )
        else:
            self._run_concurrent(pending, results, emit_for_key)

        # Phase 3: build final output in input order (no callback here)
        out: list[Grade] = []
        for sub, _, _, key in entries:
            grade = restamp(results[key], sub.submission_id)
            self._grades[sub.submission_id] = grade
            self._key_of[sub.submission_id] = key
            out.append(grade)
        return out

    # -- overrides -----------------------------------------------------------
    def _override_grade(self, key: str, item_ids: tuple[str, ...]) -> Grade:
        ids = awarded_items(self.question, item_ids)
        return Grade(
            submission_id="OVERRIDE",
            item_ids=list(ids),
            score=score_items(self.question, ids),
            max_score=self.question.max_score,
            reason=reason_text(self.question, ids),
            tier=0,
            status="auto",
            flags=["teacher_override"],
            model=self.model,
            provider=self.provider,
            prompt_version=self.prompt_version,
            rubric_version=self.question.rubric_version,
        )

    def apply_teacher_override(self, key: str, item_ids, *, teacher_id: str, reason: str) -> int:
        if not teacher_id or not reason:
            raise ValueError("a teacher override requires who (teacher_id) and why (reason)")
        ids = awarded_items(self.question, item_ids)
        self._overrides[key] = ids
        template = self._override_grade(key, ids)

        if key in self._hash_of:
            self.cache.put(key, self._hash_of[key], template)

        affected = [sid for sid, k in self._key_of.items() if k == key]
        for sid in affected:
            self._grades[sid] = restamp(template, sid)

        when = self._clock().isoformat()
        self._override_log.append({
            "key": key, "teacher_id": teacher_id, "reason": reason, "when": when,
            "item_ids": list(ids), "score": template.score, "affected": list(affected),
        })
        logger.info(
            "teacher override key=%s who=%s when=%s why=%s affected=%d",
            key, teacher_id, when, reason, len(affected),
        )
        return len(affected)

    @property
    def grades(self) -> list[Grade]:
        return list(self._grades.values())

    @property
    def override_log(self) -> tuple[dict, ...]:
        return tuple(self._override_log)

    def stats(self) -> dict:
        return {
            "calls": self.calls,
            "retry_calls": self.retry_calls,
            "unique_keys": self._unique_keys,
            "graded": len(self._grades),
            "overrides": len(self._override_log),
        }
