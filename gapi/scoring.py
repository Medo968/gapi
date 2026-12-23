"""Score and reason computation (T4, extended for GAPISP v2.0 Task 2 polarity).

The model returns rubric item IDs only. Every number and every word of
explanation is produced here, in code, from the rubric. Nothing is typed by hand
and nothing is taken from the model's prose.

Polarity:
  * ``add`` items add ``points`` when earned; missing ``add`` items produce
    "Missing items: ..." / "البنود الناقصة: ...".
  * ``deduct`` items subtract ``points`` when matched; matched ``deduct`` items
    produce "Deducted: ..." / "تم خصم: ...".
  * Penalty-only rubrics (no ``add`` items) start from ``question.max_score``
    and subtract matched ``deduct`` items.
  * Final scores are clamped to ``[0.0, question.max_score]``.

F8: an empty answer scores zero in EVERY profile. A symbol-only answer scores
zero in the `text` profile ONLY, because "<" and "=" are legitimate whole
answers in `strict` and `math`.

This module does not build a Grade. Tier, status, flags, model and provider are
decided by the router and the pipeline (T8).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .schema import Question, RubricItem

# Wire token meaning "no rubric items earned". The parser (T6) normally turns it
# into an empty list; accepting it here keeps the T4 contract directly testable.
NO_ITEMS = "-"

REASON_ALL_MET = {
    "ar": "تم استيفاء جميع بنود التصحيح.",
    "en": "All rubric items met.",
}
REASON_MISSING = {
    "ar": "البنود الناقصة: {items}",
    "en": "Missing items: {items}",
}
REASON_DEDUCTED = {
    "ar": "تم خصم: {items}",
    "en": "Deducted: {items}",
}
REASON_EMPTY = {
    "ar": "إجابة فارغة: لا توجد بنود مستوفاة.",
    "en": "Empty answer: no rubric items met.",
}
REASON_SYMBOL_ONLY = {
    "ar": "إجابة تحتوي على رموز فقط: لا توجد بنود مستوفاة.",
    "en": "Symbol-only answer: no rubric items met.",
}

_SEPARATOR = {"ar": "؛ ", "en": "; "}


@dataclass(frozen=True, slots=True)
class ScoreResult:
    item_ids: tuple[str, ...]
    score: float
    max_score: float
    reason: str
    forced_zero: str | None = None


def _sum_points(items: Iterable[RubricItem]) -> float:
    """fsum avoids binary float drift; 6 dp is far beyond any real rubric."""
    return round(math.fsum(item.points for item in items), 6)


def awarded_items(question: Question, item_ids: Sequence[str] | str) -> tuple[str, ...]:
    """Validate the model's item ids and return them in rubric order."""
    if isinstance(item_ids, str):
        item_ids = [item_ids]
    ids = tuple(item_ids)

    if ids == (NO_ITEMS,):
        return ()
    if NO_ITEMS in ids:
        raise ValueError(f"{NO_ITEMS!r} cannot be combined with rubric item ids")

    known = set(question.item_ids)
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ValueError(f"unknown rubric item ids: {unknown}")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate rubric item ids in model output")

    chosen = set(ids)
    return tuple(i for i in question.item_ids if i in chosen)


def missing_items(question: Question, item_ids: Sequence[str] | str) -> tuple[RubricItem, ...]:
    """Return missing 'add' rubric items in rubric order."""
    chosen = set(awarded_items(question, item_ids))
    return tuple(
        item for item in question.items
        if item.polarity == "add" and item.id not in chosen
    )


def deducted_items(question: Question, item_ids: Sequence[str] | str) -> tuple[RubricItem, ...]:
    """Return matched 'deduct' rubric items in rubric order."""
    chosen = set(awarded_items(question, item_ids))
    return tuple(
        item for item in question.items
        if item.polarity == "deduct" and item.id in chosen
    )


def score_items(question: Question, item_ids: Sequence[str] | str) -> float:
    chosen = set(awarded_items(question, item_ids))
    has_add = any(item.polarity == "add" for item in question.items)
    earned_add = _sum_points(
        item for item in question.items if item.polarity == "add" and item.id in chosen
    )
    applied_deduct = _sum_points(
        item for item in question.items if item.polarity == "deduct" and item.id in chosen
    )
    base = earned_add if has_add else question.max_score
    raw = round(base - applied_deduct, 6)
    return min(question.max_score, max(0.0, raw))


def forced_zero_reason(question: Question, grader_form: str) -> str | None:
    """F8. `grader_form` is normalize(answer, question)[0], not the hash form."""
    if not grader_form.strip():
        return "empty"
    if question.profile == "text" and not any(ch.isalnum() for ch in grader_form):
        return "symbol_only"
    return None


def _item_text(item: RubricItem, lang: str) -> str:
    if lang == "en":
        return item.text_en if item.text_en is not None else item.text_ar
    return item.text_ar


def reason_text(
    question: Question,
    item_ids: Sequence[str] | str,
    *,
    forced_zero: str | None = None,
) -> str:
    lang = question.lang
    if forced_zero == "empty":
        return REASON_EMPTY[lang]
    if forced_zero == "symbol_only":
        return REASON_SYMBOL_ONLY[lang]

    missing = missing_items(question, item_ids)
    deducted = deducted_items(question, item_ids)
    if not missing and not deducted:
        return REASON_ALL_MET[lang]

    parts: list[str] = []
    if missing:
        rendered_missing = _SEPARATOR[lang].join(
            f"{item.id} ({_item_text(item, lang)})" for item in missing
        )
        parts.append(REASON_MISSING[lang].format(items=rendered_missing))
    if deducted:
        rendered_deducted = _SEPARATOR[lang].join(
            f"{item.id} ({_item_text(item, lang)})" for item in deducted
        )
        parts.append(REASON_DEDUCTED[lang].format(items=rendered_deducted))
    return _SEPARATOR[lang].join(parts)


def score_answer(
    question: Question,
    grader_form: str,
    item_ids: Sequence[str] | str,
) -> ScoreResult:
    """Main entry point. Pass normalize(answer, question)[0] as grader_form."""
    ids = awarded_items(question, item_ids)
    zero = forced_zero_reason(question, grader_form)
    if zero is not None:
        ids = ()

    return ScoreResult(
        item_ids=ids,
        score=0.0 if zero is not None else score_items(question, ids),
        max_score=question.max_score,
        reason=reason_text(question, ids, forced_zero=zero),
        forced_zero=zero,
    )
