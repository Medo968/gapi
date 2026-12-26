"""Teacher accounts, token auth, and structured exam definitions.

Persisted via ``system_state`` keys (``teachers_registry`` and
``exam_definitions_registry``) so they work identically across
InMemorySubmissionStore, SqliteStore, and PgStore without extra migrations.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TEACHERS_STATE_KEY = "teachers_registry"
EXAMS_STATE_KEY = "exam_definitions_registry"

_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_teacher_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_teacher_token() -> str:
    return f"tch_{secrets.token_urlsafe(24)}"


def _slugify(value: str, prefix: str = "item") -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", value.strip().lower()).strip("-_")
    if not s:
        s = f"{prefix}-{secrets.token_hex(3)}"
    return s[:32]


# ------------------------------------------------------------ Exam models ----

class McqOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class McqQuestionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["mcq"] = "mcq"
    header: str = Field(min_length=1)
    options: list[McqOption] = Field(min_length=2)
    allow_multiple: bool = False
    max_choices: int = Field(default=1, ge=1)
    correct_option_ids: list[str] = Field(min_length=1)
    score: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def _validate_choices(self) -> "McqQuestionSpec":
        option_ids = [o.id for o in self.options]
        if len(set(option_ids)) != len(option_ids):
            raise ValueError("MCQ option ids must be unique")
        valid_ids = set(option_ids)
        for cid in self.correct_option_ids:
            if cid not in valid_ids:
                raise ValueError(f"correct_option_id {cid!r} not in options")
        n = len(self.options)
        if self.allow_multiple:
            if self.max_choices < 2 or self.max_choices > n:
                raise ValueError(f"max_choices must be between 2 and {n} when allow_multiple is true")
            if len(self.correct_option_ids) > self.max_choices:
                raise ValueError("number of correct_option_ids cannot exceed max_choices")
        else:
            if len(self.correct_option_ids) != 1:
                raise ValueError("single-choice MCQ must have exactly 1 correct option")
            self.max_choices = 1
        return self


class BoolQuestionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["bool"] = "bool"
    header: str = Field(min_length=1)
    correct_answer: bool
    score: float = Field(default=1.0, gt=0)


class EssayRubricSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    score: float = Field(default=1.0, gt=0)


class EssayQuestionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["essay"] = "essay"
    header: str = Field(min_length=1)
    rubrics: list[EssayRubricSpec] = Field(min_length=1)
    accepted_answers: list[str] = Field(default_factory=list)

    @property
    def total_score(self) -> float:
        return round(sum(r.score for r in self.rubrics), 4)


QuestionSpec = McqQuestionSpec | BoolQuestionSpec | EssayQuestionSpec


class TeacherPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int | None = Field(default=None, ge=1, le=50)
    provider: str | None = None
    model: str | None = None
    use_peak_time: bool = True
    enabled: bool = True


class ExamDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exam_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    tenant_id: str = Field(default="default", min_length=1)
    teacher_id: str | None = None
    created_by_role: Literal["admin", "teacher"] = "admin"
    enabled: bool = True
    use_peak_time: bool | None = None
    provider: str | None = None
    model: str | None = None
    batch_size: int | None = Field(default=None, ge=1, le=50)
    questions: list[QuestionSpec] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)

    def summary(self) -> dict[str, Any]:
        counts = {"mcq": 0, "bool": 0, "essay": 0}
        total_score = 0.0
        for q in self.questions:
            counts[q.type] += 1
            if isinstance(q, EssayQuestionSpec):
                total_score += sum(r.score for r in q.rubrics)
            else:
                total_score += q.score
        return {
            "exam_id": self.exam_id,
            "title": self.title,
            "tenant_id": self.tenant_id,
            "teacher_id": self.teacher_id,
            "created_by_role": self.created_by_role,
            "enabled": self.enabled,
            "use_peak_time": self.use_peak_time,
            "provider": self.provider,
            "model": self.model,
            "batch_size": self.batch_size,
            "question_count": len(self.questions),
            "counts": counts,
            "total_score": round(total_score, 4),
            "questions": [q.model_dump(mode="json") for q in self.questions],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


# --------------------------------------------------------- State helpers ----

def _read_json(store, key: str, default: Any) -> Any:
    if not hasattr(store, "get_system_state"):
        return default
    raw = store.get_system_state(key)
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _write_json(store, key: str, value: Any) -> None:
    if not hasattr(store, "set_system_state"):
        raise RuntimeError("store does not support set_system_state")
    store.set_system_state(key, json.dumps(value, ensure_ascii=False))


# --------------------------------------------------------- Teacher CRUD -----

def _public_teacher(rec: dict[str, Any]) -> dict[str, Any]:
    raw_prefs = rec.get("preferences") or {}
    try:
        prefs = TeacherPreferences.model_validate(raw_prefs).model_dump(mode="json")
    except Exception:
        prefs = TeacherPreferences().model_dump(mode="json")
    return {
        "teacher_id": rec["teacher_id"],
        "name": rec["name"],
        "tenant_id": rec["tenant_id"],
        "active": bool(rec.get("active", True)),
        "priority": int(rec.get("priority", 100)),
        "preferences": prefs,
        "created_at": rec.get("created_at"),
    }


DEFAULT_TEACHER_PRIORITY = 100


def _teacher_sort_key(rec: dict[str, Any]) -> tuple[int, int, str]:
    p = int(rec.get("priority", DEFAULT_TEACHER_PRIORITY))
    if p == -1:
        return (0, 0, rec["teacher_id"])
    return (1, -p, rec["teacher_id"])


def list_teachers(store) -> list[dict[str, Any]]:
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    items = [_public_teacher(rec) for rec in data.values()]
    items.sort(key=_teacher_sort_key)
    return items


def teacher_priority_map(store) -> dict[str, int]:
    """Return {tenant_id: highest priority among active teachers in that tenant}.

    Priority ``-1`` is the special exclusive highest priority (takes up to all 2400 slots).
    """
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    out: dict[str, int] = {}
    for rec in data.values():
        if not rec.get("active", True):
            continue
        ten = rec.get("tenant_id") or rec.get("teacher_id")
        if not ten:
            continue
        prio = int(rec.get("priority", DEFAULT_TEACHER_PRIORITY))
        if ten not in out:
            out[ten] = prio
        elif out[ten] == -1:
            continue
        elif prio == -1 or prio > out[ten]:
            out[ten] = prio
    return out


def get_teacher(store, teacher_id: str) -> dict[str, Any] | None:
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    rec = data.get(teacher_id)
    return _public_teacher(rec) if rec else None


def find_teacher_by_token(store, raw_token: str) -> dict[str, Any] | None:
    if not raw_token:
        return None
    digest = hash_teacher_token(raw_token)
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    for rec in data.values():
        if not rec.get("active", True):
            continue
        stored = rec.get("token_hash", "")
        if stored and hmac.compare_digest(stored, digest):
            return _public_teacher(rec)
    return None


def create_teacher(
    store,
    *,
    name: str,
    teacher_id: str | None = None,
    tenant_id: str | None = None,
    priority: int = DEFAULT_TEACHER_PRIORITY,
) -> tuple[dict[str, Any], str]:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("teacher name must be non-empty")
    tid = (teacher_id or "").strip() or _slugify(clean_name, prefix="teacher")
    if not _ID_RE.match(tid):
        raise ValueError("teacher_id must match [a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
    prio = int(priority)
    if prio != -1 and not 0 <= prio <= 10000:
        raise ValueError("priority must be -1 (exclusive highest) or between 0 and 10000")
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    if tid in data:
        raise ValueError(f"teacher_id {tid!r} already exists")
    ten = (tenant_id or "").strip() or tid
    raw_token = generate_teacher_token()
    rec = {
        "teacher_id": tid,
        "name": clean_name,
        "tenant_id": ten,
        "token_hash": hash_teacher_token(raw_token),
        "active": True,
        "priority": prio,
        "created_at": _now_iso(),
    }
    data[tid] = rec
    _write_json(store, TEACHERS_STATE_KEY, data)
    return _public_teacher(rec), raw_token


def set_teacher_priority(store, teacher_id: str, priority: int) -> dict[str, Any] | None:
    prio = int(priority)
    if prio != -1 and not 0 <= prio <= 10000:
        raise ValueError("priority must be -1 (exclusive highest) or between 0 and 10000")
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    rec = data.get(teacher_id)
    if rec is None:
        return None
    rec["priority"] = prio
    data[teacher_id] = rec
    _write_json(store, TEACHERS_STATE_KEY, data)
    return _public_teacher(rec)


def get_teacher_preferences(store, teacher_id: str) -> dict[str, Any] | None:
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    rec = data.get(teacher_id)
    if rec is None:
        return None
    raw_prefs = rec.get("preferences") or {}
    try:
        return TeacherPreferences.model_validate(raw_prefs).model_dump(mode="json")
    except Exception:
        return TeacherPreferences().model_dump(mode="json")


def set_teacher_preferences(
    store,
    teacher_id: str,
    updates: dict[str, Any],
) -> dict[str, Any] | None:
    """Merge and persist default exam preferences on a teacher record."""
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    rec = data.get(teacher_id)
    if rec is None:
        return None
    current = rec.get("preferences") or {}
    merged = dict(current)
    for k in ("batch_size", "provider", "model", "use_peak_time", "enabled"):
        if k in updates:
            val = updates[k]
            if k in ("provider", "model") and isinstance(val, str):
                val = val.strip() or None
            merged[k] = val
    prefs = TeacherPreferences.model_validate(merged)
    rec["preferences"] = prefs.model_dump(mode="json")
    data[teacher_id] = rec
    _write_json(store, TEACHERS_STATE_KEY, data)
    return _public_teacher(rec)


def resolve_exam_effective_settings(
    store,
    exam: ExamDefinition,
) -> dict[str, Any]:
    """Resolve effective settings for an exam, falling back to teacher preferences."""
    prefs = (
        get_teacher_preferences(store, exam.teacher_id)
        if exam.teacher_id
        else None
    ) or TeacherPreferences().model_dump(mode="json")
    return {
        "enabled": bool(exam.enabled),
        "use_peak_time": prefs["use_peak_time"] if exam.use_peak_time is None else bool(exam.use_peak_time),
        "batch_size": exam.batch_size if exam.batch_size is not None else prefs["batch_size"],
        "provider": exam.provider or prefs["provider"],
        "model": exam.model or prefs["model"],
        "teacher_preferences": prefs,
    }


def rotate_teacher_token(store, teacher_id: str) -> tuple[dict[str, Any], str] | None:
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    rec = data.get(teacher_id)
    if rec is None:
        return None
    raw_token = generate_teacher_token()
    rec["token_hash"] = hash_teacher_token(raw_token)
    data[teacher_id] = rec
    _write_json(store, TEACHERS_STATE_KEY, data)
    return _public_teacher(rec), raw_token


def delete_teacher(store, teacher_id: str) -> bool:
    data = _read_json(store, TEACHERS_STATE_KEY, {})
    if teacher_id not in data:
        return False
    del data[teacher_id]
    _write_json(store, TEACHERS_STATE_KEY, data)
    return True


# ----------------------------------------------------------- Exam CRUD ------

def list_exam_definitions(
    store,
    *,
    teacher_id: str | None = None,
    tenant_id: str | None = None,
) -> list[dict[str, Any]]:
    data = _read_json(store, EXAMS_STATE_KEY, {})
    out: list[dict[str, Any]] = []
    for raw in data.values():
        exam = ExamDefinition.model_validate(raw)
        if teacher_id is not None and exam.teacher_id != teacher_id:
            continue
        if tenant_id is not None and exam.tenant_id != tenant_id:
            continue
        out.append(exam.summary())
    out.sort(key=lambda r: (r["tenant_id"], r["exam_id"]))
    return out


def get_exam_definition(store, tenant_id: str, exam_id: str) -> ExamDefinition | None:
    data = _read_json(store, EXAMS_STATE_KEY, {})
    raw = data.get(f"{tenant_id}/{exam_id}")
    if raw is None:
        return None
    return ExamDefinition.model_validate(raw)


def save_exam_definition(store, exam: ExamDefinition) -> dict[str, Any]:
    data = _read_json(store, EXAMS_STATE_KEY, {})
    key = f"{exam.tenant_id}/{exam.exam_id}"
    now = _now_iso()
    existing = data.get(key)
    updated = exam.model_copy(
        update={
            "created_at": existing["created_at"] if existing else now,
            "updated_at": now,
        }
    )
    data[key] = updated.model_dump(mode="json")
    _write_json(store, EXAMS_STATE_KEY, data)
    return updated.summary()


def set_exam_batch_size(
    store,
    tenant_id: str,
    exam_id: str,
    batch_size: int | None,
) -> dict[str, Any] | None:
    """Update per-exam batch_size (1..50, or None for worker default) and sync ExamBoxConfig."""
    if batch_size is not None:
        bs = int(batch_size)
        if not 1 <= bs <= 50:
            raise ValueError("batch_size must be between 1 and 50 (or None for default)")
    else:
        bs = None
    existing = get_exam_definition(store, tenant_id, exam_id)
    if existing is None:
        return None
    updated = existing.model_copy(update={"batch_size": bs})
    saved = save_exam_definition(store, updated)
    if hasattr(store, "get_exam_box") and hasattr(store, "upsert_exam_box"):
        eb = store.get_exam_box(tenant_id, exam_id)
        if eb is not None and bs is not None:
            store.upsert_exam_box(eb.model_copy(update={"batch_size": bs}))
    return saved


def set_exam_settings(
    store,
    tenant_id: str,
    exam_id: str,
    updates: dict[str, Any],
) -> dict[str, Any] | None:
    """Update per-exam settings (enabled, use_peak_time, batch_size, provider, model)."""
    existing = get_exam_definition(store, tenant_id, exam_id)
    if existing is None:
        return None
    patch: dict[str, Any] = {}
    if "enabled" in updates and updates["enabled"] is not None:
        patch["enabled"] = bool(updates["enabled"])
    if "use_peak_time" in updates:
        patch["use_peak_time"] = None if updates["use_peak_time"] is None else bool(updates["use_peak_time"])
    if "batch_size" in updates:
        bs = updates["batch_size"]
        if bs is not None:
            bs = int(bs)
            if not 1 <= bs <= 50:
                raise ValueError("batch_size must be between 1 and 50 (or None for default)")
        patch["batch_size"] = bs
    if "provider" in updates:
        val = updates["provider"]
        patch["provider"] = val.strip() or None if isinstance(val, str) else None
    if "model" in updates:
        val = updates["model"]
        patch["model"] = val.strip() or None if isinstance(val, str) else None
    updated = existing.model_copy(update=patch)
    saved = save_exam_definition(store, updated)
    if hasattr(store, "get_exam_box") and hasattr(store, "upsert_exam_box"):
        eb = store.get_exam_box(tenant_id, exam_id)
        if eb is not None:
            eb_patch: dict[str, Any] = {}
            if "batch_size" in patch and patch["batch_size"] is not None:
                eb_patch["batch_size"] = patch["batch_size"]
            if "provider" in patch and patch["provider"]:
                eb_patch["provider_primary"] = patch["provider"]
            if "model" in patch and patch["model"]:
                eb_patch["model_slug"] = patch["model"]
            if "enabled" in patch:
                eb_patch["is_paused"] = not patch["enabled"]
            if eb_patch:
                store.upsert_exam_box(eb.model_copy(update=eb_patch))
    return saved


def delete_exam_definition(store, tenant_id: str, exam_id: str) -> bool:
    data = _read_json(store, EXAMS_STATE_KEY, {})
    key = f"{tenant_id}/{exam_id}"
    if key not in data:
        return False
    del data[key]
    _write_json(store, EXAMS_STATE_KEY, data)
    return True


# ----------------------------------------- Sync to grading worker / hooks ----

_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")


def _detect_lang(text: str) -> Literal["ar", "en"]:
    return "ar" if _ARABIC_RE.search(text or "") else "en"


def _exam_question_id(exam_id: str, index_1based: int) -> str:
    return f"{exam_id}_q{index_1based}"


def _build_synthetic_calibration(item_ids: list[str]) -> list:
    from .schema import CALIBRATION_COUNT, CalibrationAnswer

    if not item_ids:
        return [CalibrationAnswer(answer=f"cal-{i}", item_ids=[]) for i in range(CALIBRATION_COUNT)]
    out = []
    for i in range(CALIBRATION_COUNT):
        picked = item_ids if i % 2 == 0 else []
        out.append(CalibrationAnswer(answer=f"sample-{i + 1}", item_ids=picked))
    return out


def exam_to_questions(exam: ExamDefinition, *, rubric_version: str = "v1") -> list:
    """Convert a structured ExamDefinition into schema.Question records."""
    from .schema import Question, RubricItem

    questions = []
    for idx, spec in enumerate(exam.questions, start=1):
        qid = _exam_question_id(exam.exam_id, idx)
        lang = _detect_lang(spec.header)
        if isinstance(spec, McqQuestionSpec):
            opts_text = "\n".join(f"- {o.id}: {o.text}" for o in spec.options)
            text = f"[MCQ] {spec.header}\n{opts_text}"
            items = [
                RubricItem(
                    id="R1",
                    text_ar=f"Correct choice(s): {', '.join(spec.correct_option_ids)}",
                    text_en=f"Correct choice(s): {', '.join(spec.correct_option_ids)}",
                    points=float(spec.score),
                    polarity="add",
                )
            ]
            profile = "strict"
        elif isinstance(spec, BoolQuestionSpec):
            expected = "True" if spec.correct_answer else "False"
            text = f"[BOOL] {spec.header}"
            items = [
                RubricItem(
                    id="R1",
                    text_ar=f"Correct answer: {expected}",
                    text_en=f"Correct answer: {expected}",
                    points=float(spec.score),
                    polarity="add",
                )
            ]
            profile = "strict"
        else:
            text = spec.header
            items = [
                RubricItem(
                    id=f"R{r_idx}",
                    text_ar=r.question,
                    text_en=r.question,
                    points=float(r.score),
                    polarity="add",
                )
                for r_idx, r in enumerate(spec.rubrics, start=1)
            ]
            profile = "text"

        cal = _build_synthetic_calibration([it.id for it in items])
        questions.append(
            Question(
                exam_id=exam.exam_id,
                question_id=qid,
                tenant_id=exam.tenant_id,
                lang=lang,
                text=text,
                rubric_version=rubric_version,
                items=items,
                calibration=cal,
                profile=profile,
                tolerance=0.0,
            )
        )
    return questions


def sync_exam_to_questions(store, exam: ExamDefinition, *, rubric_version: str = "v1") -> list[str]:
    """Persist each question from a dashboard ExamDefinition into store.save_question."""
    if not hasattr(store, "save_question"):
        return []
    synced: list[str] = []
    for q in exam_to_questions(exam, rubric_version=rubric_version):
        store.save_question(exam.tenant_id, q)
        synced.append(q.question_id)
    return synced


def _find_exam_question_spec(
    store,
    tenant_id: str,
    exam_id: str,
    question_id: str,
) -> QuestionSpec | None:
    exam = get_exam_definition(store, tenant_id, exam_id)
    if exam is None:
        return None
    prefix = f"{exam_id}_q"
    if not question_id.startswith(prefix):
        return None
    suffix = question_id[len(prefix):]
    if not suffix.isdigit():
        return None
    idx = int(suffix) - 1
    if idx < 0 or idx >= len(exam.questions):
        return None
    return exam.questions[idx]


def find_objective_spec(
    store,
    tenant_id: str,
    exam_id: str,
    question_id: str,
) -> McqQuestionSpec | BoolQuestionSpec | None:
    """Return the MCQ or Bool spec for a synced dashboard question, else None."""
    spec = _find_exam_question_spec(store, tenant_id, exam_id, question_id)
    if isinstance(spec, (McqQuestionSpec, BoolQuestionSpec)):
        return spec
    return None


def find_essay_spec(
    store,
    tenant_id: str,
    exam_id: str,
    question_id: str,
) -> EssayQuestionSpec | None:
    """Return the EssayQuestionSpec for a synced dashboard question, else None."""
    spec = _find_exam_question_spec(store, tenant_id, exam_id, question_id)
    if isinstance(spec, EssayQuestionSpec):
        return spec
    return None


_EXACT_TASHKEEL_RE = re.compile(r"[\u0640\u064B-\u0652\u0656-\u065F\u0670\u06D6-\u06ED]")
_EXACT_PUNCT_RE = re.compile(r"[.,،;؛:!؟?'\"()\[\]{}«»]")
_TRAILING_NOTE_RE = re.compile(r"(?:\s*\([^)]*\))+\s*$")


def _normalize_exact_arabic(text: str) -> str:
    """Normalize whitespace, tashkeel, tatweel, trailing parenthetical notes, and
    punctuation while preserving hamza, alef forms, and taa marbuta so Arabic
    grammar endings stay exact."""
    cleaned = _TRAILING_NOTE_RE.sub("", (text or "").strip())
    cleaned = _EXACT_TASHKEEL_RE.sub("", cleaned)
    cleaned = _EXACT_PUNCT_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def grade_accepted_answer(
    spec: EssayQuestionSpec,
    *,
    submission_id: str,
    answer: str,
    rubric_version: str = "v1",
):
    """Deterministically award full marks if answer matches one of spec.accepted_answers."""
    if not spec.accepted_answers or not (answer or "").strip():
        return None
    norm_ans = _normalize_exact_arabic(answer)
    if not norm_ans:
        return None
    accepted = {_normalize_exact_arabic(a) for a in spec.accepted_answers if (a or "").strip()}
    if norm_ans not in accepted:
        return None
    from .schema import Grade
    item_ids = [f"R{i}" for i in range(1, len(spec.rubrics) + 1)]
    max_score = float(spec.total_score)
    return Grade(
        submission_id=submission_id,
        item_ids=item_ids,
        score=max_score,
        max_score=max_score,
        reason="Exact match with accepted model answer",
        tier=1,
        status="auto",
        flags=["deterministic_model_answer"],
        model="model-answer-rule-v1",
        provider="deterministic",
        prompt_version="model-answer-v1",
        rubric_version=rubric_version,
    )


_TRUE_TOKENS = {"true", "t", "1", "yes", "y", "صح", "صواب", "نعم", "صحيح"}
_FALSE_TOKENS = {"false", "f", "0", "no", "n", "خطأ", "خطا", "غلط", "لا", "خاطئ"}


def _parse_bool_answer(answer: str) -> bool | None:
    norm = re.sub(r"[\s\.,!؟?]+", "", (answer or "").strip().lower())
    if norm in _TRUE_TOKENS:
        return True
    if norm in _FALSE_TOKENS:
        return False
    return None


def _parse_mcq_selection(answer: str, spec: McqQuestionSpec) -> list[str]:
    raw = (answer or "").strip()
    if not raw:
        return []
    by_lower_id = {o.id.strip().lower(): o.id for o in spec.options}
    by_lower_text = {o.text.strip().lower(): o.id for o in spec.options}

    candidates: list[str] = []
    if raw.startswith("["):
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, list):
                candidates = [str(x).strip() for x in loaded if str(x).strip()]
        except Exception:
            candidates = []
    if not candidates:
        lower = raw.lower()
        if lower in by_lower_id:
            return [by_lower_id[lower]]
        if lower in by_lower_text:
            return [by_lower_text[lower]]
        parts = [p.strip() for p in re.split(r"[,;/\n]+|\s+", raw) if p.strip()]
        candidates = parts

    selected: list[str] = []
    seen: set[str] = set()
    for part in candidates:
        key = part.lower()
        matched = by_lower_id.get(key) or by_lower_text.get(key)
        if matched and matched not in seen:
            seen.add(matched)
            selected.append(matched)
    return selected


def grade_objective_question(
    spec: McqQuestionSpec | BoolQuestionSpec,
    *,
    submission_id: str,
    answer: str,
    rubric_version: str = "v1",
):
    """Deterministically grade an MCQ or Bool submission with zero LLM tokens."""
    from .schema import Grade

    max_score = float(spec.score)
    if not (answer or "").strip():
        return Grade(
            submission_id=submission_id,
            item_ids=[],
            score=0.0,
            max_score=max_score,
            reason="Empty answer",
            tier=1,
            status="auto",
            flags=["empty_answer"],
            model="objective-rule-v1",
            provider="deterministic",
            prompt_version="objective-v1",
            rubric_version=rubric_version,
        )

    if isinstance(spec, BoolQuestionSpec):
        parsed = _parse_bool_answer(answer)
        if parsed is None:
            return Grade(
                submission_id=submission_id,
                item_ids=[],
                score=0.0,
                max_score=max_score,
                reason=f"Could not parse boolean answer: {answer!r}",
                tier=3,
                status="review",
                flags=["unparseable_bool_answer"],
                model="objective-rule-v1",
                provider="deterministic",
                prompt_version="objective-v1",
                rubric_version=rubric_version,
            )
        correct = parsed == spec.correct_answer
        return Grade(
            submission_id=submission_id,
            item_ids=["R1"] if correct else [],
            score=max_score if correct else 0.0,
            max_score=max_score,
            reason="Correct" if correct else f"Expected {spec.correct_answer}",
            tier=1,
            status="auto",
            flags=["deterministic_objective"],
            model="objective-rule-v1",
            provider="deterministic",
            prompt_version="objective-v1",
            rubric_version=rubric_version,
        )

    # MCQ
    selected = _parse_mcq_selection(answer, spec)
    if not selected:
        return Grade(
            submission_id=submission_id,
            item_ids=[],
            score=0.0,
            max_score=max_score,
            reason=f"Could not match option(s) from answer: {answer!r}",
            tier=3,
            status="review",
            flags=["unparseable_mcq_answer"],
            model="objective-rule-v1",
            provider="deterministic",
            prompt_version="objective-v1",
            rubric_version=rubric_version,
        )
    if spec.allow_multiple and len(selected) > spec.max_choices:
        return Grade(
            submission_id=submission_id,
            item_ids=[],
            score=0.0,
            max_score=max_score,
            reason=f"Selected {len(selected)} options; maximum allowed is {spec.max_choices}",
            tier=1,
            status="auto",
            flags=["deterministic_objective", "too_many_choices"],
            model="objective-rule-v1",
            provider="deterministic",
            prompt_version="objective-v1",
            rubric_version=rubric_version,
        )
    correct_set = {cid.lower() for cid in spec.correct_option_ids}
    selected_set = {sid.lower() for sid in selected}
    is_exact = selected_set == correct_set
    return Grade(
        submission_id=submission_id,
        item_ids=["R1"] if is_exact else [],
        score=max_score if is_exact else 0.0,
        max_score=max_score,
        reason="Correct" if is_exact else f"Expected {', '.join(spec.correct_option_ids)}",
        tier=1,
        status="auto",
        flags=["deterministic_objective"],
        model="objective-rule-v1",
        provider="deterministic",
        prompt_version="objective-v1",
        rubric_version=rubric_version,
    )


def maybe_enqueue_student_exam_webhook(
    store,
    tenant_id: str,
    exam_id: str,
    student_id: str,
) -> bool:
    """Enqueue a student_exam_completed webhook once when all questions for that student are graded."""
    from .tenants import split_namespaced

    if not student_id or not hasattr(store, "enqueue_webhook_event") or not hasattr(store, "get_tenant_webhook"):
        return False
    url = store.get_tenant_webhook(tenant_id)
    if not url:
        return False
    if not hasattr(store, "list_questions") or not hasattr(store, "grades_page"):
        return False

    questions = store.list_questions(tenant_id=tenant_id, exam_id=exam_id)
    if not questions:
        return False
    exam_qids = {q.question_id for q in questions}
    max_by_q = {
        q.question_id: float(sum(item.points for item in q.items if getattr(item, "polarity", "add") == "add"))
        for q in questions
    }

    sent_key = f"student_webhook_sent:{tenant_id}:{exam_id}:{student_id}"
    if hasattr(store, "get_system_state") and store.get_system_state(sent_key) == "1":
        return False

    answers = []
    graded_qids: set[str] = set()
    total_score = 0.0
    max_score = 0.0
    review_count = 0

    if hasattr(store, "get_student_question_grades"):
        rows = store.get_student_question_grades(tenant_id, student_id, exam_qids)
        for graded_at, sub_qid, g in rows:
            graded_qids.add(sub_qid)
            out = g.model_dump(mode="json")
            out["submission_id"] = split_namespaced(g.submission_id)[1]
            out["question_id"] = sub_qid
            out["graded_at"] = graded_at
            answers.append(out)
            total_score += float(g.score)
            max_score += float(g.max_score if g.max_score > 0 else max_by_q.get(sub_qid, 0.0))
            if g.status == "review":
                review_count += 1
    else:
        after = None
        while True:
            page = store.grades_page(tenant_id, after=after, limit=1000)
            if not page:
                break
            for graded_at, g in page:
                full = store.get_submission_full(g.submission_id) if hasattr(store, "get_submission_full") else None
                sub_qid = (full or {}).get("question_id")
                sub_student = (full or {}).get("student_id")
                if sub_student != student_id or sub_qid not in exam_qids:
                    continue
                graded_qids.add(sub_qid)
                out = g.model_dump(mode="json")
                out["submission_id"] = split_namespaced(g.submission_id)[1]
                out["question_id"] = sub_qid
                out["graded_at"] = graded_at
                answers.append(out)
                total_score += float(g.score)
                max_score += float(g.max_score if g.max_score > 0 else max_by_q.get(sub_qid, 0.0))
                if g.status == "review":
                    review_count += 1
            if len(page) < 1000:
                break
            after = (page[-1][0], page[-1][1].submission_id)

    if not exam_qids.issubset(graded_qids):
        return False

    answers.sort(key=lambda a: (a.get("question_id") or "", a.get("submission_id") or ""))
    now_iso = _now_iso()
    payload = {
        "event": "student_exam_completed",
        "tenant_id": tenant_id,
        "exam_id": exam_id,
        "student_id": student_id,
        "total_score": round(total_score, 4),
        "max_score": round(max_score, 4),
        "percent": round((total_score / max_score) * 100.0, 2) if max_score > 0 else 0.0,
        "status": "review" if review_count > 0 else "complete",
        "graded_count": len(answers),
        "question_count": len(exam_qids),
        "review_count": review_count,
        "answers": answers,
        "at": now_iso,
    }
    store.enqueue_webhook_event(tenant_id, json.dumps(payload), now_iso)
    if hasattr(store, "set_system_state"):
        store.set_system_state(sent_key, "1")
    return True

