"""Contract types (T1). Section 3 of the execution plan is the source of truth.

Phase 1 scope: validation only. Normalization is T2, scoring is T4, routing is T8.

Every model forbids extra fields, so a hand-typed `score` can never enter the
system: scores are computed from rubric points, never authored.
"""

from __future__ import annotations

import math

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# R<n> (reward/add) or P<n> (penalty/deduct) with a positive integer and no leading zeros.
# The wire regex [RP]\d+ is looser; R0 / R01 / P0 / P01 therefore land as "unknown item".
ItemId = Annotated[str, Field(pattern=r"^[RP][1-9]\d*$")]
NonEmptyText = Annotated[str, Field(min_length=1)]
Points = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Polarity = Literal["add", "deduct"]

Lang = Literal["ar", "en"]
Profile = Literal["text", "strict", "math"]
# Tier meaning (C4, authorized by Medo):
#   0 = cache hit or teacher override (no work done)
#   1 = deterministic zero (empty or symbol-only answer, computed locally)
#   2 = LLM graded (first attempt or retry; flag "retried" if retry)
#   3 = status == "review" for any reason (routing trigger, validation failure, llm_error)
Tier = Literal[0, 1, 2, 3]
Status = Literal["auto", "review"]

CALIBRATION_COUNT = 25


def _not_blank(value):
    if value is not None and not value.strip():
        raise ValueError("must not be blank")
    return value


def _unique_item_ids(values: list[str]) -> list[str]:
    if len(set(values)) != len(values):
        seen: set[str] = set()
        dupes: list[str] = []
        for v in values:
            if v in seen and v not in dupes:
                dupes.append(v)
            seen.add(v)
        raise ValueError(f"duplicate rubric item ids: {dupes}")
    return values


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class RubricItem(_Contract):
    id: ItemId
    text_ar: NonEmptyText
    text_en: NonEmptyText | None = None
    points: Points
    polarity: Polarity = "add"

    @field_validator("text_ar", "text_en")
    @classmethod
    def _text_not_blank(cls, v):
        return _not_blank(v)


class CalibrationAnswer(_Contract):
    """A teacher-calibrated answer. `score` is computed from the rubric, never
    typed, so extra='forbid' rejects any authored score field."""

    answer: str
    item_ids: list[ItemId]

    @field_validator("item_ids")
    @classmethod
    def _ids_unique(cls, v):
        return _unique_item_ids(v)


class Question(_Contract):
    exam_id: NonEmptyText
    question_id: NonEmptyText
    tenant_id: NonEmptyText = "default"
    subject: NonEmptyText | None = None
    lang: Lang
    text: NonEmptyText
    rubric_version: NonEmptyText
    items: list[RubricItem] = Field(min_length=1)
    calibration: list[CalibrationAnswer]
    profile: Profile
    fold_letters: bool = False
    tolerance: NonNegative
    # C6: optional routing thresholds. All default to None (off) so existing
    # questions behave exactly as before.
    pass_mark: float | None = Field(default=None, ge=0)
    pass_mark_distance: float | None = Field(default=None, ge=0)
    length_min: int | None = Field(default=None, ge=0)
    length_max: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _routing_thresholds_consistent(self):
        if self.pass_mark_distance is not None and self.pass_mark is None:
            raise ValueError("pass_mark_distance requires pass_mark to be set")
        return self

    @field_validator("exam_id", "question_id", "subject", "text", "rubric_version")
    @classmethod
    def _text_not_blank(cls, v):
        return _not_blank(v)

    @model_validator(mode="after")
    def _rubric_and_calibration_consistent(self):
        ids = [item.id for item in self.items]
        _unique_item_ids(ids)

        if len(self.calibration) != CALIBRATION_COUNT:
            raise ValueError(
                f"calibration must have exactly {CALIBRATION_COUNT} answers, "
                f"got {len(self.calibration)}"
            )

        known = set(ids)
        for n, cal in enumerate(self.calibration, start=1):
            unknown = [x for x in cal.item_ids if x not in known]
            if unknown:
                raise ValueError(
                    f"calibration[{n}] references unknown rubric items: {unknown}"
                )
        return self

    @property
    def item_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.items)

    @property
    def max_score(self) -> float:
        """Rubric total. Sums 'add' items; falls back to 'deduct' sum for penalty-only rubrics."""
        add_items = [item.points for item in self.items if item.polarity == "add"]
        if add_items:
            return round(math.fsum(add_items), 6)
        return round(math.fsum(item.points for item in self.items), 6)


class Submission(_Contract):
    """student_id is carried for the grade record only. It must never reach an
    LLM payload; T5 enforces that."""

    submission_id: NonEmptyText
    student_id: NonEmptyText
    question_id: NonEmptyText
    answer: str


class Grade(_Contract):
    submission_id: NonEmptyText
    item_ids: list[ItemId]
    score: NonNegative
    max_score: Points
    reason: str
    tier: Tier
    status: Status
    flags: list[str] = Field(default_factory=list)
    model: str
    provider: str
    prompt_version: str
    rubric_version: str

    @field_validator("item_ids")
    @classmethod
    def _ids_unique(cls, v):
        return _unique_item_ids(v)
