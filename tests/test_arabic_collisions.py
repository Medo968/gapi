"""Task 10 — Arabic normalization collision & exam-box wiring tests."""

from __future__ import annotations

import pytest

from gapi.exam_box import ExamBoxConfig
from gapi.llm import LLMReply, TokenUsage
from gapi.normalize import normalize
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.schema import Submission

pytestmark = pytest.mark.synthetic


class _StubClient:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt: str) -> LLMReply:
        self.calls += 1
        lines = [ln for ln in prompt.splitlines() if ln.startswith(tuple(f"{i}|" for i in range(1, 51)))]
        # Match actual indexed lines only
        idx_lines = [ln.split("|", 1)[0] for ln in lines if "<ans_" in ln]
        return LLMReply(
            text="\n".join(f"{i}|R1" for i in idx_lines),
            model="mock",
            provider="mock",
            usage=TokenUsage(),
        )


def test_unify_taa_marbuta_in_hash_flag(make_question):
    q = make_question("text")
    g1, h1 = normalize("مكتبة", q, unify_taa_marbuta_in_hash=False)
    g2, h2 = normalize("مكتبه", q, unify_taa_marbuta_in_hash=False)
    assert h1 != h2
    assert g1 == "مكتبة" and g2 == "مكتبه"

    g3, h3 = normalize("مكتبة", q, unify_taa_marbuta_in_hash=True)
    g4, h4 = normalize("مكتبه", q, unify_taa_marbuta_in_hash=True)
    assert h3 == h4
    assert g3 == "مكتبة" and g4 == "مكتبه"


def test_unify_taa_marbuta_wired_from_exam_box_dedups_batch(make_question):
    q = make_question("text")
    box_off = ExamBoxConfig(exam_id=q.exam_id, tenant_id="t1", unify_taa_marbuta_in_hash=False)
    box_on = ExamBoxConfig(exam_id=q.exam_id, tenant_id="t1", unify_taa_marbuta_in_hash=True)
    subs = [
        Submission(submission_id="S1", student_id="STU-1", question_id=q.question_id, answer="مكتبة"),
        Submission(submission_id="S2", student_id="STU-2", question_id=q.question_id, answer="مكتبه"),
    ]

    p_off = Pipeline(q, _StubClient(), model="mock", provider="mock", config=PipelineConfig(batch_size=2, allow_small=True), exam_box=box_off)
    p_off.grade(subs)
    assert p_off.stats()["unique_keys"] == 2

    p_on = Pipeline(q, _StubClient(), model="mock", provider="mock", config=PipelineConfig(batch_size=2, allow_small=True), exam_box=box_on)
    p_on.grade(subs)
    assert p_on.stats()["unique_keys"] == 1


def test_subject_mode_math_science_wired_from_exam_box(make_question):
    q = make_question("text", fold_letters=False)
    box_default = ExamBoxConfig(exam_id=q.exam_id, tenant_id="t1", subject_mode="general")
    box_math = ExamBoxConfig(exam_id=q.exam_id, tenant_id="t1", subject_mode="math_science")
    subs = [
        Submission(submission_id="S1", student_id="STU-1", question_id=q.question_id, answer="H₂O"),
    ]
    p_def = Pipeline(q, _StubClient(), model="mock", provider="mock", config=PipelineConfig(batch_size=1, allow_small=True), exam_box=box_default)
    p_def.grade(subs)
    p_math = Pipeline(q, _StubClient(), model="mock", provider="mock", config=PipelineConfig(batch_size=1, allow_small=True), exam_box=box_math)
    p_math.grade(subs)
    assert p_def.hash_forms_by_submission()["S1"] == normalize("H₂O", q, subject_mode="general")[1]
    assert p_math.hash_forms_by_submission()["S1"] == normalize("H₂O", q, subject_mode="math_science")[1]


def test_fold_letters_hamza_and_alif_maqsura(make_question):
    q_fold = make_question("text", fold_letters=True)
    q_nofold = make_question("text", fold_letters=False)

    assert normalize("أحمد", q_fold)[1] == normalize("احمد", q_fold)[1]
    assert normalize("إسلام", q_fold)[1] == normalize("اسلام", q_fold)[1]
    assert normalize("آمال", q_fold)[1] == normalize("امال", q_fold)[1]
    assert normalize("في", q_fold)[1] == normalize("فى", q_fold)[1]

    assert normalize("أحمد", q_nofold)[1] != normalize("احمد", q_nofold)[1]
    assert normalize("في", q_nofold)[1] != normalize("فى", q_nofold)[1]


def test_arabic_indic_digits_and_decimals(make_question):
    q = make_question("math")
    assert normalize("٥٠", q)[1] == normalize("50", q)[1]
    assert normalize("٠.٥", q)[1] == normalize("0.5", q)[1]


def test_percent_never_stripped_and_decimal_distinct(make_question):
    q = make_question("math")
    assert normalize("50%", q)[1] != normalize("50", q)[1]
    assert "%" in normalize("50%", q)[1]
    assert normalize(".5", q)[1] != normalize("5", q)[1]


def test_trailing_period_stripped_but_numeric_separators_preserved(make_question):
    q = make_question("text")
    assert normalize("مكتبة.", q)[1] == normalize("مكتبة", q)[1]
    assert normalize("2.5", q)[1] == "2.5"
    assert normalize("2,5", q)[1] == "2,5"
    assert normalize("2،5", q)[1] == "2،5"
    assert normalize("2.5", q)[1] != normalize("2,5", q)[1]
