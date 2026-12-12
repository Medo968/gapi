"""T1 — contract types (section 3). Tests written before the implementation.

All data here is SYNTHETIC plumbing data, never accuracy evidence (rule 6).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gapi.schema import (
    CALIBRATION_COUNT,
    CalibrationAnswer,
    Grade,
    Question,
    RubricItem,
    Submission,
)

pytestmark = pytest.mark.synthetic


def _cal(n=CALIBRATION_COUNT, item_ids=None):
    ids = ["R1"] if item_ids is None else item_ids
    return [{"answer": f"synthetic answer {i}", "item_ids": list(ids)} for i in range(n)]


# --------------------------------------------------------------- RubricItem --
def test_rubric_item_minimal():
    item = RubricItem(id="R1", text_ar="بند", points=1)
    assert item.text_en is None
    assert item.points == 1.0


@pytest.mark.parametrize("bad", ["1", "R", "r1", "X1", "R1a", "", "R0", "R01", "R-1", "RR1"])
def test_rubric_item_id_pattern(bad):
    with pytest.raises(ValidationError):
        RubricItem(id=bad, text_ar="بند", points=1)


@pytest.mark.parametrize("points", [0, -1, -0.5])
def test_non_positive_points_rejected(points):
    with pytest.raises(ValidationError):
        RubricItem(id="R1", text_ar="بند", points=points)


@pytest.mark.parametrize("points", [0.5, 1, 2.5])
def test_positive_points_accepted(points):
    assert RubricItem(id="R1", text_ar="بند", points=points).points == points


@pytest.mark.parametrize("points", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_points_rejected(points):
    with pytest.raises(ValidationError):
        RubricItem(id="R1", text_ar="بند", points=points)


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_blank_rubric_text_rejected(text):
    with pytest.raises(ValidationError):
        RubricItem(id="R1", text_ar=text, points=1)


def test_rubric_item_forbids_extra_fields():
    with pytest.raises(ValidationError):
        RubricItem(id="R1", text_ar="بند", points=1, awarded_fraction=0.5)


def test_rubric_item_is_frozen():
    item = RubricItem(id="R1", text_ar="بند", points=1)
    with pytest.raises(ValidationError):
        item.points = 5


# ---------------------------------------------------------- CalibrationAnswer --
def test_calibration_accepts_empty_item_ids():
    assert CalibrationAnswer(answer="لا أعرف", item_ids=[]).item_ids == []


def test_calibration_rejects_typed_score():
    with pytest.raises(ValidationError, match="score"):
        CalibrationAnswer(answer="x", item_ids=["R1"], score=2)


def test_calibration_rejects_duplicate_item_ids():
    with pytest.raises(ValidationError, match="duplicate"):
        CalibrationAnswer(answer="x", item_ids=["R1", "R1"])


def test_calibration_rejects_malformed_item_id():
    with pytest.raises(ValidationError):
        CalibrationAnswer(answer="x", item_ids=["1"])


def test_calibration_allows_empty_answer():
    assert CalibrationAnswer(answer="", item_ids=[]).answer == ""


# ------------------------------------------------------------------ Question --
def test_question_valid(question_dict):
    q = Question.model_validate(question_dict())
    assert q.fold_letters is False
    assert len(q.calibration) == CALIBRATION_COUNT
    assert q.max_score == pytest.approx(1.5)
    assert q.item_ids == ("R1", "R2")


def test_duplicate_rubric_ids_rejected(question_dict):
    dup = [
        {"id": "R1", "text_ar": "بند", "points": 1},
        {"id": "R1", "text_ar": "بند مكرر", "points": 1},
    ]
    with pytest.raises(ValidationError, match="duplicate rubric item ids"):
        Question.model_validate(question_dict(items=dup))


@pytest.mark.parametrize("n", [0, 1, 24, 26, 50])
def test_calibration_count_must_be_exactly_25(question_dict, n):
    with pytest.raises(ValidationError, match="exactly 25"):
        Question.model_validate(question_dict(calibration=_cal(n)))


def test_calibration_unknown_item_rejected(question_dict):
    cal = _cal()
    cal[0]["item_ids"] = ["R9"]
    with pytest.raises(ValidationError, match="unknown rubric items"):
        Question.model_validate(question_dict(calibration=cal))


def test_calibration_typed_score_rejected_at_question_level(question_dict):
    cal = _cal()
    cal[3]["score"] = 1.5
    with pytest.raises(ValidationError, match="score"):
        Question.model_validate(question_dict(calibration=cal))


def test_question_needs_at_least_one_item(question_dict):
    with pytest.raises(ValidationError):
        Question.model_validate(question_dict(items=[]))


@pytest.mark.parametrize("lang", ["fr", "AR", ""])
def test_lang_must_be_ar_or_en(question_dict, lang):
    with pytest.raises(ValidationError):
        Question.model_validate(question_dict(lang=lang))


@pytest.mark.parametrize("profile", ["fuzzy", "Math", ""])
def test_profile_is_a_closed_set(question_dict, profile):
    with pytest.raises(ValidationError):
        Question.model_validate(question_dict(profile=profile))


def test_negative_tolerance_rejected(question_dict):
    with pytest.raises(ValidationError):
        Question.model_validate(question_dict(tolerance=-0.5))


def test_fold_letters_defaults_off(question_dict):
    data = question_dict()
    del data["fold_letters"]
    assert Question.model_validate(data).fold_letters is False


def test_question_forbids_extra_fields(question_dict):
    with pytest.raises(ValidationError):
        Question.model_validate(question_dict(not_a_real_field=1))


# ---------------------------------------------------------------- Submission --
def test_submission_holds_identity_but_allows_empty_answer():
    s = Submission(submission_id="S1", student_id="STU-1", question_id="Q1", answer="")
    assert s.student_id == "STU-1"
    assert s.answer == ""


def test_submission_forbids_extra_fields():
    with pytest.raises(ValidationError):
        Submission(submission_id="S1", student_id="STU-1", question_id="Q1", answer="x", name="Medo")


# --------------------------------------------------------------------- Grade --
def _grade(**overrides):
    data = {
        "submission_id": "S1",
        "item_ids": ["R1"],
        "score": 1.0,
        "max_score": 1.5,
        "reason": "synthetic reason",
        "tier": 1,
        "status": "auto",
        "flags": [],
        "model": "mock",
        "provider": "mock",
        "prompt_version": "p1",
        "rubric_version": "v1",
    }
    data.update(overrides)
    return data


def test_grade_valid():
    g = Grade.model_validate(_grade())
    assert g.tier == 1
    assert g.status == "auto"


@pytest.mark.parametrize("tier", [-1, 4, 1.5])
def test_grade_tier_is_0_to_3(tier):
    with pytest.raises(ValidationError):
        Grade.model_validate(_grade(tier=tier))


@pytest.mark.parametrize("status", ["AUTO", "pending", ""])
def test_grade_status_is_auto_or_review(status):
    with pytest.raises(ValidationError):
        Grade.model_validate(_grade(status=status))


def test_grade_rejects_negative_score():
    with pytest.raises(ValidationError):
        Grade.model_validate(_grade(score=-1))


def test_grade_rejects_duplicate_item_ids():
    with pytest.raises(ValidationError, match="duplicate"):
        Grade.model_validate(_grade(item_ids=["R1", "R1"]))


# ------------------------------------------------- C6 optional routing fields --
def test_question_routing_fields_optional_by_default(question_dict):
    q = Question.model_validate(question_dict())
    assert q.pass_mark is None
    assert q.pass_mark_distance is None
    assert q.length_min is None
    assert q.length_max is None


def test_question_routing_fields_accept_values(question_dict):
    q = Question.model_validate(question_dict(
        pass_mark=1.0, pass_mark_distance=0.5, length_min=2, length_max=100))
    assert q.pass_mark == 1.0
    assert q.pass_mark_distance == 0.5
    assert q.length_min == 2
    assert q.length_max == 100


@pytest.mark.parametrize("field", ["pass_mark", "pass_mark_distance", "length_min", "length_max"])
def test_question_routing_fields_reject_negative(question_dict, field):
    with pytest.raises(ValidationError):
        Question.model_validate(question_dict(**{field: -1}))


def test_question_distance_requires_pass_mark(question_dict):
    with pytest.raises(ValidationError):
        Question.model_validate(question_dict(pass_mark_distance=0.5))