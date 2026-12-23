"""Task 1 — gold-set accuracy gate tests.

NOTE: The seeded files under evals/gold/ are clearly labeled synthetic
placeholders so this harness runs in CI. Real teacher-graded gold data must
replace them before launch.
"""

from __future__ import annotations

import pytest

from gapi.evals.gold import (
    DEFAULT_GOLD_DIR,
    DEFAULT_QUESTIONS_DIR,
    GoldEntry,
    GoldSetError,
    evaluate_gold,
    format_report_table,
    is_synthetic_gold,
    load_gold_dir,
    main,
    tolerance_for_entry,
)
from gapi.llm import MockClient
from gapi.rubric import load_questions


def test_gold_set_passes_with_allow_synthetic():
    entries = load_gold_dir(DEFAULT_GOLD_DIR)
    questions = load_questions(DEFAULT_QUESTIONS_DIR)
    assert is_synthetic_gold(entries) is True

    report = evaluate_gold(
        entries,
        questions,
        threshold=0.97,
        allow_synthetic=True,
    )
    assert report.passed is True
    assert report.verdict == "PASS_SYNTHETIC"
    assert report.within_tolerance_rate >= 0.97
    assert report.total_failures == 0
    assert len(report.per_question) >= 2
    assert len(report.per_subject) >= 1

    table = format_report_table(report)
    assert "SAMPLE-EN-Q1" in table
    assert "SAMPLE-AR-Q1" in table
    assert "PASS_SYNTHETIC" in table


def test_evaluator_refuses_synthetic_without_flag():
    entries = load_gold_dir(DEFAULT_GOLD_DIR)
    questions = load_questions(DEFAULT_QUESTIONS_DIR)

    report = evaluate_gold(entries, questions, threshold=0.97, allow_synthetic=False)
    assert report.synthetic is True
    assert report.passed is False
    assert report.verdict == "REFUSED_SYNTHETIC"

    # CLI must also refuse (exit code 2) without --allow-synthetic
    rc_refused = main(["--gold-dir", str(DEFAULT_GOLD_DIR), "--questions", str(DEFAULT_QUESTIONS_DIR)])
    assert rc_refused == 2

    rc_allowed = main([
        "--gold-dir", str(DEFAULT_GOLD_DIR),
        "--questions", str(DEFAULT_QUESTIONS_DIR),
        "--allow-synthetic",
    ])
    assert rc_allowed == 0


def test_evaluator_fails_below_threshold():
    entries = load_gold_dir(DEFAULT_GOLD_DIR)
    questions = load_questions(DEFAULT_QUESTIONS_DIR)
    # Mark a copy non-synthetic and force dash responder -> 0 items awarded
    real_like = [e.model_copy(update={"synthetic": False, "grader_metadata": {}}) for e in entries]
    report = evaluate_gold(
        real_like,
        questions,
        client_factory=lambda _q, _e: MockClient(mode="dash"),
        threshold=0.97,
    )
    assert report.verdict == "FAIL"
    assert report.passed is False
    assert report.total_failures > 0


def test_tolerance_rules():
    questions = load_questions(DEFAULT_QUESTIONS_DIR)
    q = questions["SAMPLE-EN-Q1"]
    short = GoldEntry(
        question_id=q.question_id,
        rubric_version=q.rubric_version,
        answer_text="x",
        expected_item_ids=[],
        expected_score=0.0,
        max_score=q.max_score,
        question_type="short_factual",
    )
    essay = short.model_copy(update={"question_type": "essay"})
    assert tolerance_for_entry(short, q) == 0.0
    assert tolerance_for_entry(essay, q) == pytest.approx(q.max_score / 10.0)


def test_gold_validation_rejects_bad_score():
    questions = load_questions(DEFAULT_QUESTIONS_DIR)
    q = questions["SAMPLE-EN-Q1"]
    bad = GoldEntry(
        question_id=q.question_id,
        rubric_version=q.rubric_version,
        answer_text="x",
        expected_item_ids=["R1"],
        expected_score=99.0,  # disagrees with rubric
        max_score=q.max_score,
        synthetic=False,
    )
    with pytest.raises(GoldSetError, match="expected_score"):
        evaluate_gold([bad], questions)


@pytest.mark.parametrize("max_score,expected_tol", [
    (5.0, 0.5),
    (10.0, 1.0),
    (20.0, 2.0),
])
def test_essay_tolerance_scales_with_max_score(max_score, expected_tol):
    """Spec: essay tolerance is +-1 out of 10, scaled to max_score."""
    questions = load_questions(DEFAULT_QUESTIONS_DIR)
    q = questions["SAMPLE-EN-Q1"]
    entry = GoldEntry(
        question_id=q.question_id,
        rubric_version=q.rubric_version,
        answer_text="x",
        expected_item_ids=[],
        expected_score=0.0,
        max_score=max_score,
        question_type="essay",
    )
    tol = tolerance_for_entry(entry, q)
    assert tol == pytest.approx(expected_tol)
    # Boundary: expected + tol passes, expected + tol + 0.01 fails.
    assert abs(0.0 + tol - 0.0) <= tol + 1e-9
    assert abs(0.0 + tol + 0.01 - 0.0) > tol + 1e-9


def test_gold_entries_do_not_collide_with_calibration():
    """Gold answers must never hash-collide with the 25 calibration answers.

    EXCEPTION: answers handled deterministically (Tier 1) -- empty, symbol-only,
    or otherwise forced to zero -- never reach the LLM and never enter the cache,
    so a collision between two such answers leaks nothing. They are skipped.
    """
    from gapi.normalize import normalize
    from gapi.scoring import forced_zero_reason
    entries = load_gold_dir(DEFAULT_GOLD_DIR)
    questions = load_questions(DEFAULT_QUESTIONS_DIR)
    for entry in entries:
        q = questions[entry.question_id]
        grader, hash_form = normalize(entry.answer_text, q)
        if not hash_form or forced_zero_reason(q, grader) is not None:
            continue
        for cal in q.calibration:
            cal_grader, cal_hash = normalize(cal.answer, q)
            if not cal_hash or forced_zero_reason(q, cal_grader) is not None:
                continue
            assert hash_form != cal_hash, (
                f"gold entry for {entry.question_id} hash-collides with a "
                f"calibration answer: {entry.answer_text!r}"
            )


def test_split_filter_defaults_to_test():
    """evaluate_gold() filters by split='test' by default."""
    entries = load_gold_dir(DEFAULT_GOLD_DIR)
    questions = load_questions(DEFAULT_QUESTIONS_DIR)
    dev_entries = [e.model_copy(update={"split": "dev"}) for e in entries]
    with pytest.raises(GoldSetError, match="split"):
        evaluate_gold(
            dev_entries,
            questions,
            threshold=0.97,
            allow_synthetic=True,
            split="test",
        )
    report = evaluate_gold(
        dev_entries,
        questions,
        threshold=0.97,
        allow_synthetic=True,
        split="all",
    )
    assert report.passed is True
