"""T4 — score and reason computation. Fix F8.

Written before the implementation. SYNTHETIC plumbing data only (rule 6).
"""

from __future__ import annotations

import pytest

from gapi.normalize import normalize
from gapi.scoring import (
    NO_ITEMS,
    REASON_ALL_MET,
    REASON_EMPTY,
    REASON_MISSING,
    REASON_SYMBOL_ONLY,
    ScoreResult,
    awarded_items,
    forced_zero_reason,
    missing_items,
    reason_text,
    score_answer,
    score_items,
)

pytestmark = pytest.mark.synthetic


# ------------------------------------------------------------------- score ----
def test_score_is_the_sum_of_item_points(make_question):
    q = make_question("text")
    assert score_items(q, ["R1"]) == 1.0
    assert score_items(q, ["R2"]) == 0.5
    assert score_items(q, ["R1", "R2"]) == 1.5


def test_no_items_scores_zero(make_question):
    assert score_items(make_question("text"), []) == 0.0


def test_dash_sentinel_scores_zero(make_question):
    q = make_question("text")
    assert score_items(q, [NO_ITEMS]) == 0.0
    assert score_items(q, NO_ITEMS) == 0.0
    assert score_answer(q, "some answer", [NO_ITEMS]).score == 0.0


def test_dash_cannot_be_combined_with_items(make_question):
    with pytest.raises(ValueError, match="cannot be combined"):
        score_items(make_question("text"), [NO_ITEMS, "R1"])


def test_unknown_item_is_rejected(make_question):
    with pytest.raises(ValueError, match="unknown rubric item ids"):
        score_items(make_question("text"), ["R9"])


def test_duplicate_item_is_rejected(make_question):
    with pytest.raises(ValueError, match="duplicate"):
        score_items(make_question("text"), ["R1", "R1"])


def test_items_are_canonicalised_to_rubric_order(make_question):
    assert awarded_items(make_question("text"), ["R2", "R1"]) == ("R1", "R2")


def test_fractional_points_sum_cleanly(make_question):
    q = make_question(
        "text",
        items=[
            {"id": "R1", "text_ar": "بند", "points": 0.1},
            {"id": "R2", "text_ar": "بند", "points": 0.2},
            {"id": "R3", "text_ar": "بند", "points": 0.3},
        ],
        calibration=[{"answer": f"a{i}", "item_ids": ["R1"]} for i in range(25)],
    )
    assert score_items(q, ["R1", "R2", "R3"]) == 0.6
    assert q.max_score == 0.6


def test_score_never_exceeds_max(make_question):
    q = make_question("text")
    r = score_answer(q, "answer", ["R1", "R2"])
    assert r.score == r.max_score == q.max_score


def test_score_result_is_frozen(make_question):
    r = score_answer(make_question("text"), "answer", ["R1"])
    with pytest.raises(Exception):
        r.score = 99


# ------------------------------------------------------------------ reason ----
def test_reason_lists_missing_items_in_arabic(make_question):
    q = make_question("text", lang="ar")
    reason = reason_text(q, ["R1"])
    assert reason == REASON_MISSING["ar"].format(items=f"R2 ({q.items[1].text_ar})")
    assert "R2" in reason
    assert q.items[1].text_ar in reason
    assert "R1" not in reason


def test_reason_lists_missing_items_in_english(make_question):
    q = make_question("text", lang="en")
    reason = reason_text(q, ["R1"])
    assert reason == REASON_MISSING["en"].format(items=f"R2 ({q.items[1].text_en})")
    assert "R2" in reason
    assert q.items[1].text_en in reason


def test_english_reason_falls_back_to_arabic_text(make_question):
    q = make_question(
        "text",
        lang="en",
        items=[
            {"id": "R1", "text_ar": "بند أول", "points": 1},
            {"id": "R2", "text_ar": "بند ثان", "points": 0.5},
        ],
        calibration=[{"answer": f"a{i}", "item_ids": ["R1"]} for i in range(25)],
    )
    reason = reason_text(q, ["R1"])
    assert q.items[1].text_ar in reason


def test_missing_items_follow_rubric_order(make_question):
    q = make_question("text")
    assert [i.id for i in missing_items(q, [])] == ["R1", "R2"]
    assert [i.id for i in missing_items(q, ["R2"])] == ["R1"]


def test_all_met_message(make_question):
    q = make_question("text")
    assert reason_text(q, ["R1", "R2"]) == REASON_ALL_MET["ar"]
    en = make_question("text", lang="en")
    assert reason_text(en, ["R1", "R2"]) == REASON_ALL_MET["en"]


def test_reason_language_is_the_question_language(make_question):
    ar = reason_text(make_question("text", lang="ar"), [])
    en = reason_text(make_question("text", lang="en"), [])
    assert any("\u0600" <= c <= "\u06ff" for c in ar)
    assert en.isascii()


def test_templates_are_in_the_right_script():
    for table in (REASON_ALL_MET, REASON_MISSING, REASON_EMPTY, REASON_SYMBOL_ONLY):
        assert any("\u0600" <= c <= "\u06ff" for c in table["ar"])
        assert table["en"].isascii()


# --------------------------------------------------------- F8 forced zeros ----
@pytest.mark.parametrize("profile", ["text", "strict", "math"])
def test_empty_answer_is_zero_everywhere(make_question, profile):
    q = make_question(profile)
    assert forced_zero_reason(q, "") == "empty"
    r = score_answer(q, "", ["R1", "R2"])
    assert r.score == 0.0
    assert r.item_ids == ()
    assert r.forced_zero == "empty"
    assert r.reason == REASON_EMPTY[q.lang]


@pytest.mark.parametrize("symbol", ["...", "<", "=", "%", "؟", "+ -"])
def test_symbol_only_is_zero_in_text(make_question, symbol):
    q = make_question("text")
    assert forced_zero_reason(q, symbol) == "symbol_only"
    r = score_answer(q, symbol, ["R1"])
    assert r.score == 0.0
    assert r.reason == REASON_SYMBOL_ONLY["ar"]


@pytest.mark.parametrize("profile", ["strict", "math"])
@pytest.mark.parametrize("symbol", ["<", "=", ">", "%"])
def test_symbol_answers_are_gradable_outside_text(make_question, profile, symbol):
    """F8: '<' and '=' can be the whole answer in strict and math."""
    q = make_question(profile)
    assert forced_zero_reason(q, symbol) is None
    r = score_answer(q, symbol, ["R1"])
    assert r.score == 1.0
    assert r.item_ids == ("R1",)
    assert r.forced_zero is None


@pytest.mark.parametrize("answer", ["-2", "50%", "3.5", "x = 2"])
def test_answers_with_alphanumerics_are_not_symbol_only(make_question, answer):
    assert forced_zero_reason(make_question("text"), answer) is None


def test_minus_as_an_answer_in_math_is_not_forced_to_zero(make_question):
    q = make_question("math")
    r = score_answer(q, "-", ["R1"])
    assert r.score == 1.0
    assert r.forced_zero is None


def test_whitespace_only_normalizes_to_empty_then_zero(make_question):
    q = make_question("text")
    grader, _ = normalize("   \n\t ", q)
    assert score_answer(q, grader, ["R1"]).score == 0.0


def test_delimiters_only_normalize_to_empty_then_zero(make_question):
    q = make_question("math")
    grader, _ = normalize("\u27e6\u27e7", q)
    assert score_answer(q, grader, ["R1"]).score == 0.0


def test_forced_zero_overrides_model_items_but_keeps_max(make_question):
    q = make_question("text")
    r = score_answer(q, "", ["R1", "R2"])
    assert isinstance(r, ScoreResult)
    assert r.score == 0.0
    assert r.max_score == q.max_score


def test_normal_answer_keeps_items_and_reports_missing(make_question):
    q = make_question("text")
    grader, _ = normalize("إجابة جزئية", q)
    r = score_answer(q, grader, ["R1"])
    assert r.score == 1.0
    assert r.forced_zero is None
    assert r.reason == REASON_MISSING["ar"].format(items=f"R2 ({q.items[1].text_ar})")
    assert "R2" in r.reason


def test_reason_joins_multiple_missing_items_with_language_separator(make_question):
    q = make_question("text", lang="ar")
    expected_ar = REASON_MISSING["ar"].format(
        items=f"R1 ({q.items[0].text_ar})\u061b R2 ({q.items[1].text_ar})"
    )
    assert reason_text(q, []) == expected_ar

    e = make_question("text", lang="en")
    expected_en = REASON_MISSING["en"].format(
        items=f"R1 ({e.items[0].text_en}); R2 ({e.items[1].text_en})"
    )
    assert reason_text(e, []) == expected_en
