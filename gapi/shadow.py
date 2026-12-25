"""Admin dual-grade / shadow comparison.

Re-grades an exam's already-graded submissions using a second (test) model
WITHOUT modifying the real student grades, then computes and stores a
side-by-side comparison report (match rate, MAE, delta, token usage, and
disagreements).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from .llm import LLMClient
from .pipeline import Pipeline, PipelineConfig
from .teachers import find_objective_spec

SHADOW_STATE_PREFIX = "shadow_compare:"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _state_key(tenant_id: str, exam_id: str) -> str:
    return f"{SHADOW_STATE_PREFIX}{tenant_id}:{exam_id}"


def get_shadow_compare_report(store, tenant_id: str, exam_id: str) -> dict[str, Any] | None:
    if not hasattr(store, "get_system_state"):
        return None
    raw = store.get_system_state(_state_key(tenant_id, exam_id))
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def run_shadow_compare(
    store,
    tenant_id: str,
    exam_id: str,
    *,
    test_provider: str,
    test_model: str,
    test_client: LLMClient,
    limit_per_question: int = 100,
    batch_size: int = 20,
    include_disagreements_limit: int = 100,
) -> dict[str, Any]:
    """Grade an exam's graded essay submissions with a test model and compare."""
    questions = store.list_questions(tenant_id=tenant_id, exam_id=exam_id)
    if not questions:
        raise ValueError("no questions found for exam")

    total_compared = 0
    exact_matches = 0
    abs_error_sum = 0.0
    delta_sum = 0.0
    skipped_objective = 0
    test_prompt_tokens = 0
    test_completion_tokens = 0
    test_reasoning_tokens = 0
    test_total_tokens = 0
    main_models_seen: set[str] = set()
    main_providers_seen: set[str] = set()
    disagreements: list[dict[str, Any]] = []
    per_question: list[dict[str, Any]] = []

    def _usage_hook(usage) -> None:
        nonlocal test_prompt_tokens, test_completion_tokens, test_reasoning_tokens, test_total_tokens
        test_prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        test_completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        test_reasoning_tokens += int(getattr(usage, "reasoning_tokens", 0) or 0)
        test_total_tokens += int(getattr(usage, "total_tokens", 0) or 0)

    for q in sorted(questions, key=lambda x: x.question_id):
        if find_objective_spec(store, tenant_id, exam_id, q.question_id) is not None:
            skipped_objective += 1
            continue

        pairs = store.list_graded_submissions(tenant_id, q.question_id, limit=limit_per_question)
        if not pairs:
            continue

        subs = [sub for sub, _ in pairs]
        main_by_id = {sub.submission_id: g for sub, g in pairs}

        pipe = Pipeline(
            q,
            test_client,
            model=test_model,
            provider=test_provider,
            config=PipelineConfig(
                batch_size=max(1, min(50, int(batch_size))),
                allow_small=True,
                concurrency=1,
            ),
            usage_detail_hook=_usage_hook,
        )
        test_grades_by_id = {g.submission_id: g for g in pipe.grade(subs)}

        q_compared = 0
        q_matches = 0
        q_abs_err = 0.0
        for sub in subs:
            mg = main_by_id.get(sub.submission_id)
            tg = test_grades_by_id.get(sub.submission_id)
            if mg is None or tg is None:
                continue
            main_models_seen.add(mg.model)
            main_providers_seen.add(mg.provider)
            diff = round(float(tg.score) - float(mg.score), 4)
            abs_diff = abs(diff)
            q_compared += 1
            total_compared += 1
            q_abs_err += abs_diff
            abs_error_sum += abs_diff
            delta_sum += diff
            if abs_diff <= 1e-6:
                q_matches += 1
                exact_matches += 1
            else:
                disagreements.append({
                    "submission_id": sub.submission_id,
                    "student_id": sub.student_id,
                    "question_id": q.question_id,
                    "answer_preview": (sub.answer or "")[:160],
                    "main_score": float(mg.score),
                    "test_score": float(tg.score),
                    "max_score": float(mg.max_score),
                    "delta": diff,
                    "main_model": mg.model,
                    "main_provider": mg.provider,
                    "main_reason": mg.reason,
                    "test_reason": tg.reason,
                })

        if q_compared > 0:
            per_question.append({
                "question_id": q.question_id,
                "compared": q_compared,
                "exact_matches": q_matches,
                "exact_match_pct": round((q_matches / q_compared) * 100.0, 2),
                "mean_abs_error": round(q_abs_err / q_compared, 4),
            })

    disagreements.sort(key=lambda r: abs(r["delta"]), reverse=True)
    report: dict[str, Any] = {
        "tenant_id": tenant_id,
        "exam_id": exam_id,
        "ran_at": _now_iso(),
        "main_providers": sorted(main_providers_seen),
        "main_models": sorted(main_models_seen),
        "test_provider": test_provider,
        "test_model": test_model,
        "total_compared": total_compared,
        "skipped_objective_questions": skipped_objective,
        "exact_matches": exact_matches,
        "disagreement_count": len(disagreements),
        "exact_match_pct": round((exact_matches / total_compared) * 100.0, 2) if total_compared else 0.0,
        "mean_abs_error": round(abs_error_sum / total_compared, 4) if total_compared else 0.0,
        "avg_score_delta": round(delta_sum / total_compared, 4) if total_compared else 0.0,
        "test_usage": {
            "prompt_tokens": test_prompt_tokens,
            "completion_tokens": test_completion_tokens,
            "reasoning_tokens": test_reasoning_tokens,
            "total_tokens": test_total_tokens,
        },
        "per_question": per_question,
        "disagreements": disagreements[: max(0, int(include_disagreements_limit))],
    }

    if hasattr(store, "set_system_state"):
        store.set_system_state(_state_key(tenant_id, exam_id), json.dumps(report, ensure_ascii=False))
    return report
