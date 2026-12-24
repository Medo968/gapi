"""Registration services for exams and questions (GAPISP v2.0 Task 4)."""

from __future__ import annotations

from .exam_box import ExamBoxConfig
from .schema import Question


class RubricVersionRequired(ValueError):
    """Rubric items changed but rubric_version was not bumped."""


def _items_fingerprint(items):
    return tuple(sorted(
        (item.id, float(item.points), item.polarity, item.text_ar, item.text_en or "")
        for item in items
    ))


def register_exam_box(store, tenant_id: str, payload: dict) -> ExamBoxConfig:
    data = dict(payload)
    data.pop("tenant_id", None)
    data.pop("updated_at", None)
    data["tenant_id"] = tenant_id
    cfg = ExamBoxConfig.model_validate(data)
    existing = store.get_exam_box(tenant_id, cfg.exam_id) if hasattr(store, "get_exam_box") else None
    saved = store.upsert_exam_box(cfg)
    if hasattr(store, "append_audit_entry"):
        store.append_audit_entry(
            actor=f"tenant:{tenant_id}",
            action="exam_box.upsert_tenant",
            target_type="exam_box",
            target_id=f"{tenant_id}/{saved.exam_id}",
            tenant_id=tenant_id,
            before=existing.model_dump(mode="json") if existing is not None else None,
            after=saved.model_dump(mode="json"),
        )
    return saved


def update_exam_box(store, tenant_id: str, exam_id: str, payload: dict) -> ExamBoxConfig:
    existing = store.get_exam_box(tenant_id, exam_id)
    if existing is None:
        raise KeyError(exam_id)
    merged = existing.model_dump()
    merged.update(payload)
    merged["exam_id"] = exam_id
    merged["tenant_id"] = tenant_id
    merged.pop("updated_at", None)
    cfg = ExamBoxConfig.model_validate(merged)
    return store.upsert_exam_box(cfg)


def register_question(store, tenant_id: str, question: Question) -> Question:
    if not isinstance(question, Question):
        question = Question.model_validate(question)
    existing = store.get_question(tenant_id, question.question_id)
    if existing is not None:
        old_fp = _items_fingerprint(existing.items)
        new_fp = _items_fingerprint(question.items)
        if old_fp != new_fp and question.rubric_version == existing.rubric_version:
            raise RubricVersionRequired(
                f"rubric items for {question.question_id!r} changed but "
                f"rubric_version is still {question.rubric_version!r}; "
                f"bump rubric_version to publish the change"
            )
    saved = store.save_question(tenant_id, question)
    if hasattr(store, "append_audit_entry"):
        store.append_audit_entry(
            actor=f"tenant:{tenant_id}",
            action="question.upsert",
            target_type="question",
            target_id=f"{tenant_id}/{saved.question_id}",
            tenant_id=tenant_id,
            before={"rubric_version": existing.rubric_version} if existing is not None else None,
            after={
                "rubric_version": saved.rubric_version,
                "question_id": saved.question_id,
                "exam_id": saved.exam_id,
                "items_count": len(saved.items),
            },
        )
    return saved


def replace_calibration(store, tenant_id: str, question_id: str, calibration) -> Question:
    existing = store.get_question(tenant_id, question_id)
    if existing is None:
        raise KeyError(question_id)
    data = existing.model_dump(mode="json")
    data["calibration"] = calibration
    new_q = Question.model_validate(data)
    return store.save_question(tenant_id, new_q)


def load_questions_from_store(store, tenant_id: str | None = None) -> dict[str, Question]:
    out: dict[str, Question] = {}
    for q in store.list_questions(tenant_id=tenant_id):
        if q.question_id in out:
            raise ValueError(f"duplicate question_id {q.question_id!r} across tenants")
        out[q.question_id] = q
    return out
