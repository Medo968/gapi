# Gold set — real teacher-graded data required before launch

This directory holds held-out teacher-graded answers evaluated by
`python -m gapi.evals.gold` and `tests/test_gold_set.py`.

## Current status: SYNTHETIC PLACEHOLDER ONLY

The seeded files (`synthetic_chemistry_en.jsonl`, `synthetic_chemistry_ar.jsonl`)
are **synthetic plumbing placeholders** marked `"synthetic": true`.
The evaluator **refuses to report a pass** on synthetic data unless
`--allow-synthetic` is explicitly passed.

Replace these files with real teacher-graded held-out answers (minimum 300
`test` answers per subject) before claiming the 97% accuracy gate is met.

## Supported format (`.jsonl` or `.json`, one file per subject/question)

    {"question_id": "SAMPLE-EN-Q1", "rubric_version": "v1",
     "subject": "chemistry", "question_type": "short_factual",
     "answer_text": "...", "expected_item_ids": ["R1", "R2"],
     "expected_score": 2.0, "max_score": 3.5, "split": "test",
     "synthetic": false,
     "grader_metadata": {"grader": "teacher_1", "source": "held_out"}}

- `question_type`: `"short_factual"` (exact match tolerance `0.0`) or `"essay"`
  (default tolerance `±1` out of `10`, scaled to `max_score`).
- Strip student names and IDs before adding any real data.
