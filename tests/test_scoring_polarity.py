"""Task 2 — rubric polarity (add / deduct) tests."""

from __future__ import annotations

import pytest

from gapi.hashing import question_content_version
from gapi.parser import parse_reply
from gapi.prompts import build_prefix
from gapi.schema import Question, RubricItem
from gapi.scoring import deducted_items, missing_items, score_answer, score_items


def _cal():
    return [{"answer": f"cal {i}", "item_ids": []} for i in range(25)]


def _make_q(items, *, lang="en"):
    return Question(
        exam_id="EX1",
        question_id="Q1",
        subject="physics",
        lang=lang,
        text="Compute velocity with units.",
        rubric_version="v1",
        items=items,
        calibration=_cal(),
        profile="math",
        tolerance=0.0,
    )


def test_reward_only_default_polarity_unchanged():
    q = _make_q([
        RubricItem(id="R1", text_ar="القانون صحيح", text_en="Correct formula", points=2.0),
        RubricItem(id="R2", text_ar="الناتج صحيح", text_en="Correct value", points=3.0),
    ])
    assert all(item.polarity == "add" for item in q.items)
    assert q.max_score == 5.0
    res = score_answer(q, "v = 10 m/s", ["R1"])
    assert res.score == 2.0
    assert res.max_score == 5.0
    assert "Missing items:" in res.reason
    assert "R2 (Correct value)" in res.reason
    assert "Deducted:" not in res.reason


def test_penalty_only_rubric():
    q = _make_q([
        RubricItem(id="P1", text_ar="نقص الوحدة", text_en="Missing unit", points=1.0, polarity="deduct"),
        RubricItem(id="P2", text_ar="خطأ إشارة", text_en="Sign error", points=2.0, polarity="deduct"),
    ])
    assert q.max_score == 3.0
    assert score_items(q, []) == 3.0
    res = score_answer(q, "10", ["P1"])
    assert res.score == 2.0
    assert res.max_score == 3.0
    assert "Deducted:" in res.reason
    assert "P1 (Missing unit)" in res.reason
    assert "Missing items:" not in res.reason

    # All penalties matched -> clamped to 0
    zero_res = score_answer(q, "-10", ["P1", "P2"])
    assert zero_res.score == 0.0
    assert [i.id for i in deducted_items(q, ["P1", "P2"])] == ["P1", "P2"]
    assert missing_items(q, ["P1", "P2"]) == ()


def test_mixed_rubric_and_clamping_en():
    q = _make_q([
        RubricItem(id="R1", text_ar="القانون صحيح", text_en="Correct formula", points=3.0, polarity="add"),
        RubricItem(id="R2", text_ar="الناتج صحيح", text_en="Correct value", points=2.0, polarity="add"),
        RubricItem(id="P1", text_ar="نقص الوحدة", text_en="Missing unit", points=1.0, polarity="deduct"),
        RubricItem(id="P2", text_ar="خطأ حسابي كبير", text_en="Major error", points=5.0, polarity="deduct"),
    ])
    assert q.max_score == 5.0

    # Mixed: R1 (+3) + R2 (+2) - P1 (-1) = 4
    res = score_answer(q, "v = 10", ["R1", "R2", "P1"])
    assert res.score == 4.0
    assert res.reason == "Deducted: P1 (Missing unit)"

    # Missing add + matched deduct
    res_both = score_answer(q, "v = d/t", ["R1", "P1"])
    assert res_both.score == 2.0
    assert "Missing items: R2 (Correct value)" in res_both.reason
    assert "Deducted: P1 (Missing unit)" in res_both.reason

    # Clamp at 0 when deductions exceed earned points
    res_clamped = score_answer(q, "bad", ["P2"])
    assert res_clamped.score == 0.0


def test_mixed_rubric_reason_arabic():
    q = _make_q([
        RubricItem(id="R1", text_ar="ذكر القانون", text_en="States law", points=3.0, polarity="add"),
        RubricItem(id="R2", text_ar="التعويض الصحيح", text_en="Substitution", points=2.0, polarity="add"),
        RubricItem(id="P1", text_ar="نقص الوحدة", text_en="Missing unit", points=1.0, polarity="deduct"),
    ], lang="ar")
    res = score_answer(q, "v = 10", ["R1", "P1"])
    assert res.score == 2.0
    assert "البنود الناقصة: R2 (التعويض الصحيح)" in res.reason
    assert "تم خصم: P1 (نقص الوحدة)" in res.reason


def test_prompt_parser_and_content_version_with_polarity():
    q_add = _make_q([
        RubricItem(id="R1", text_ar="القانون", text_en="Formula", points=3.0, polarity="add"),
        RubricItem(id="P1", text_ar="نقص الوحدة", text_en="Missing unit", points=1.0, polarity="deduct"),
    ])
    prefix = build_prefix(q_add)
    assert "- R1|+3|" in prefix
    assert "- P1|-1|" in prefix

    parsed = parse_reply("1|R1,P1\n2|-\n", q_add, batch_size=2)
    assert parsed.dirty is False
    assert parsed.items[1] == ("R1", "P1")
    assert parsed.items[2] == ()

    q_flipped = _make_q([
        RubricItem(id="R1", text_ar="القانون", text_en="Formula", points=3.0, polarity="add"),
        RubricItem(id="P1", text_ar="نقص الوحدة", text_en="Missing unit", points=1.0, polarity="add"),
    ])
    assert question_content_version(q_add) != question_content_version(q_flipped)
