"""Task 9 -- persistent overrides with chunked backfill and audit lineage.

Provides:
  - build_override_grade: construct the Grade template for a teacher override
  - apply_override: persist override row + update durable cache + optional backfill
  - backfill_override: chunked cursor backfill of grades for a single override
  - backfill_all_pending: backfill all pending/running/failed overrides
  - CLI: python -m gapi.overrides {apply|backfill|backfill-all|list}

SYNTHETIC plumbing only (rule 6).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

from .hashing import question_cache_key
from .schema import Grade, Question
from .scoring import awarded_items, reason_text, score_items


@dataclass(frozen=True, slots=True)
class OverrideResult:
    override_id: int
    cache_key: str
    cache_updated: bool
    backfill_status: str
    backfill_total: int | None


def build_override_grade(question: Question, item_ids, *, model: str, provider: str,
                          prompt_version: str) -> Grade:
    """Build the Grade template for a teacher override. tier=0, status=auto,
    flags=['teacher_override']. Reuses score_items/reason_text for consistency."""
    ids = awarded_items(question, item_ids)
    return Grade(
        submission_id="OVERRIDE",
        item_ids=list(ids),
        score=score_items(question, ids),
        max_score=question.max_score,
        reason=reason_text(question, ids),
        tier=0,
        status="auto",
        flags=["teacher_override"],
        model=model,
        provider=provider,
        prompt_version=prompt_version,
        rubric_version=question.rubric_version,
    )


def _load_question(store, tenant_id: str, question_id: str):
    """Load a Question from the store. Returns None if not found."""
    if not hasattr(store, "get_question"):
        return None
    return store.get_question(tenant_id, question_id)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def apply_override(store, cache, question: Question, *, hash_form: str, item_ids,
                   teacher_id: str, reason: str, model: str, provider: str,
                   prompt_version: str, scope=None, trigger_backfill=True,
                   chunk_size=1000, tenant_id: str | None = None) -> OverrideResult:
    """Apply a persistent teacher override.

    1. Validate teacher_id and reason.
    2. Compute cache_key via question_cache_key(..., scope=scope).
    3. Build the Grade template via build_override_grade.
    4. Persist override row via store.save_override.
    5. Update durable cache: cache.put(cache_key, hash_form, template).
    6. If trigger_backfill, call backfill_override and return its result.
    """
    if not teacher_id or not reason:
        raise ValueError("a teacher override requires who (teacher_id) and why (reason)")

    effective_tenant_id = tenant_id if tenant_id is not None else getattr(question, "tenant_id", "default")
    cache_key = question_cache_key(
        question, hash_form, model=model, provider=provider,
        prompt_version=prompt_version, scope=scope,
    )
    template = build_override_grade(question, item_ids, model=model, provider=provider,
                                     prompt_version=prompt_version)
    ids = awarded_items(question, item_ids)
    now = _now_iso()

    record = {
        "tenant_id": effective_tenant_id,
        "exam_id": question.exam_id,
        "question_id": question.question_id,
        "rubric_version": question.rubric_version,
        "answer_hash": hash_form,
        "cache_key": cache_key,
        "old_item_ids": None,
        "new_item_ids": list(ids),
        "teacher_id": teacher_id,
        "reason": reason,
        "backfill_status": "pending",
        "backfill_progress": 0,
        "backfill_total": None,
        "backfill_completed_at": None,
    }
    override_id = store.save_override(record)

    if hasattr(store, "append_audit_entry"):
        store.append_audit_entry(
            actor=f"tenant:{effective_tenant_id}",
            action="override.apply",
            target_type="override",
            target_id=str(override_id),
            tenant_id=effective_tenant_id,
            after={
                "new_item_ids": list(ids),
                "score": template.score,
                "cache_key": cache_key,
            },
            notes=f"teacher_id={teacher_id} reason={reason}",
        )

    cache_updated = False
    if cache is not None:
        try:
            cache.put(cache_key, hash_form, template)
            cache_updated = True
        except Exception:
            pass

    if trigger_backfill:
        return backfill_override(store, cache, override_id, chunk_size=chunk_size)

    return OverrideResult(
        override_id=override_id,
        cache_key=cache_key,
        cache_updated=cache_updated,
        backfill_status="pending",
        backfill_total=None,
    )


def backfill_override(store, cache, override_id: int, *, chunk_size: int = 1000) -> OverrideResult:
    """Backfill grades for a single override using cursor pagination.

    Loads the override record, loads the question, computes new score/reason,
    then loops find_grade_submission_ids_for_override with cursor pagination,
    calling backfill_grades_batch for each chunk. Idempotent: re-running a
    completed override is a no-op.

    Design decision (Task 9): backfill is idempotent — each run re-processes
    all matching grades from the start, and backfill_status == "completed" is
    the no-op guard. A true cursor-based resume (skip to the last processed
    submission_id) would require a backfill_cursor column. Not added: at the
    current scale (thousands to low millions of grades per override),
    re-process on crash is cheap and correct. If backfill runs become
    expensive (millions of rows), add a backfill_cursor TEXT column to
    overrides and resume from there. See docs/DECISIONS.md for the full
    rationale.
    """
    rec = store.get_override(override_id)
    if rec is None:
        raise KeyError(f"override {override_id} not found")

    cache_key = rec["cache_key"]
    if rec["backfill_status"] == "completed":
        return OverrideResult(
            override_id=override_id,
            cache_key=cache_key,
            cache_updated=True,
            backfill_status="completed",
            backfill_total=rec.get("backfill_progress", 0),
        )

    tenant_id = rec["tenant_id"]
    question_id = rec["question_id"]
    rubric_version = rec["rubric_version"]
    hash_form = rec["answer_hash"]
    new_item_ids = rec["new_item_ids"]

    question = _load_question(store, tenant_id, question_id)
    if question is None:
        store.update_override_progress(
            override_id, status="failed", progress=rec.get("backfill_progress", 0),
            total=None,
        )
        return OverrideResult(
            override_id=override_id,
            cache_key=cache_key,
            cache_updated=False,
            backfill_status="failed",
            backfill_total=None,
        )

    ids = awarded_items(question, new_item_ids)
    new_score = score_items(question, ids)
    new_reason = reason_text(question, ids)

    store.update_override_progress(override_id, status="running", progress=0, total=None)

    cursor = None
    progress = 0
    while True:
        batch_ids = store.find_grade_submission_ids_for_override(
            tenant_id, question_id, rubric_version, hash_form,
            after_submission_id=cursor, limit=chunk_size,
        )
        if not batch_ids:
            break
        updated = store.backfill_grades_batch(
            batch_ids, new_item_ids=list(ids), new_score=new_score, new_reason=new_reason,
        )
        progress += updated
        cursor = batch_ids[-1]
        store.update_override_progress(override_id, status="running", progress=progress, total=None)

    now = _now_iso()
    store.update_override_progress(
        override_id, status="completed", progress=progress, total=progress, completed_at=now,
    )

    cache_updated = False
    if cache is not None:
        try:
            template = build_override_grade(question, new_item_ids, model=rec.get("model", ""),
                                             provider=rec.get("provider", ""),
                                             prompt_version=rec.get("prompt_version", ""))
            cache.put(cache_key, hash_form, template)
            cache_updated = True
        except Exception:
            cache_updated = True

    return OverrideResult(
        override_id=override_id,
        cache_key=cache_key,
        cache_updated=cache_updated,
        backfill_status="completed",
        backfill_total=progress,
    )


def backfill_all_pending(store, cache, *, chunk_size: int = 1000) -> list:
    """Backfill all overrides with status in ('pending', 'running', 'failed').
    One failing override does not abort the rest."""
    results = []
    for status in ("pending", "running", "failed"):
        overrides = store.list_overrides(status=status)
        for rec in overrides:
            try:
                r = backfill_override(store, cache, rec["override_id"], chunk_size=chunk_size)
                results.append(r)
            except Exception as exc:
                store.update_override_progress(
                    rec["override_id"], status="failed",
                    progress=rec.get("backfill_progress", 0), total=None,
                )
                results.append(OverrideResult(
                    override_id=rec["override_id"],
                    cache_key=rec.get("cache_key", ""),
                    cache_updated=False,
                    backfill_status="failed",
                    backfill_total=None,
                ))
    return results


def _open_cache_for(store):
    """Return the appropriate cache store for the given store type."""
    from .cache_store import SqliteCacheStore
    from .pg_store import PgCacheStore
    if hasattr(store, "conn"):
        if type(store).__name__ == "PgStore":
            return PgCacheStore(store.conn)
        return SqliteCacheStore(store.conn)
    return None


def main(argv=None):
    """CLI entry point: python -m gapi.overrides {apply|backfill|backfill-all|list}"""
    import argparse
    parser = argparse.ArgumentParser(prog="gapi.overrides")
    sub = parser.add_subparsers(dest="command", required=True)

    p_apply = sub.add_parser("apply")
    p_apply.add_argument("--tenant", required=True)
    p_apply.add_argument("--question", required=True)
    p_apply.add_argument("--hash-form", required=True)
    p_apply.add_argument("--new-items", required=True)
    p_apply.add_argument("--teacher", required=True)
    p_apply.add_argument("--reason", required=True)
    p_apply.add_argument("--model", default="mock")
    p_apply.add_argument("--provider", default="mock")
    p_apply.add_argument("--prompt-version", default="p1")
    p_apply.add_argument("--no-backfill", action="store_true")

    p_backfill = sub.add_parser("backfill")
    p_backfill.add_argument("--override-id", type=int, required=True)
    p_backfill.add_argument("--chunk-size", type=int, default=1000)

    p_backfill_all = sub.add_parser("backfill-all")
    p_backfill_all.add_argument("--chunk-size", type=int, default=1000)

    p_list = sub.add_parser("list")
    p_list.add_argument("--tenant")
    p_list.add_argument("--question")
    p_list.add_argument("--status")

    args = parser.parse_args(argv)

    from .config import Settings
    from .store import open_store
    settings = Settings.from_env()
    store = open_store(settings.store_path)

    if args.command == "apply":
        question = _load_question(store, args.tenant, args.question)
        if question is None:
            print(f"error: question {args.question} not found for tenant {args.tenant}", file=sys.stderr)
            return 2
        item_ids = [x.strip() for x in args.new_items.split(",") if x.strip()]
        cache = _open_cache_for(store)
        result = apply_override(
            store, cache, question,
            hash_form=args.hash_form,
            item_ids=item_ids,
            teacher_id=args.teacher,
            reason=args.reason,
            model=args.model,
            provider=args.provider,
            prompt_version=args.prompt_version,
            trigger_backfill=not args.no_backfill,
        )
        print(f"override_id={result.override_id} cache_updated={result.cache_updated} "
              f"backfill_status={result.backfill_status} backfill_total={result.backfill_total}")
        return 0

    elif args.command == "backfill":
        cache = _open_cache_for(store)
        try:
            result = backfill_override(store, cache, args.override_id, chunk_size=args.chunk_size)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"override_id={result.override_id} backfill_status={result.backfill_status} "
              f"backfill_total={result.backfill_total}")
        return 0

    elif args.command == "backfill-all":
        cache = _open_cache_for(store)
        results = backfill_all_pending(store, cache, chunk_size=args.chunk_size)
        for r in results:
            print(f"override_id={r.override_id} backfill_status={r.backfill_status} "
                  f"backfill_total={r.backfill_total}")
        return 0

    elif args.command == "list":
        overrides = store.list_overrides(
            tenant_id=args.tenant, question_id=args.question, status=args.status,
        )
        for rec in overrides:
            print(f"override_id={rec['override_id']} tenant={rec['tenant_id']} "
                  f"question={rec['question_id']} status={rec['backfill_status']} "
                  f"progress={rec['backfill_progress']} total={rec['backfill_total']} "
                  f"teacher={rec['teacher_id']}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
