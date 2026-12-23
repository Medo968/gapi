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
