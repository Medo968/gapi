# Sample questions — SYNTHETIC

`question_ar.json` and `question_en.json` are hand-written plumbing fixtures.
They are **not** teacher-graded gold data and must never be used to claim
accuracy (executor rule 6). Real gold lives in `evals/gold/` and is git-ignored.

Each carries exactly 25 calibration answers, as the contract requires.
`question_ar.json` uses the `math` profile so `H₂O` stays intact (fix F1).
