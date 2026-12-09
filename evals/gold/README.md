# Gold set — do not commit contents

Real teacher-graded answers. Git-ignored except this file and `.gitkeep`.

JSONL, one object per line:

    {"question_id": "...", "answer": "...", "teacher_item_ids": ["R1","R2"],
     "second_teacher_item_ids": ["R1"], "split": "dev"}

- `split` is `"dev"` or `"test"`. Tune on `dev`; touch `test` only to judge.
- Minimum 300 `test` answers per subject.
- `second_teacher_item_ids` optional; enables teacher-to-teacher agreement.
- Scores are never typed by hand — code computes them from item points.
- Strip student names and IDs before the file reaches any grader or LLM payload.
