# Sample questions — SYNTHETIC

`question_ar.json` and `question_en.json` are hand-written plumbing fixtures.
They are **not** teacher-graded gold data and must never be used to claim
accuracy (executor rule 6). Real gold lives in `evals/gold/` and is git-ignored.

Each carries exactly 25 calibration answers, as the contract requires.
`question_ar.json` uses the `math` profile so `H₂O` stays intact (fix F1).

## Routing thresholds (C6) - SYNTHETIC EXAMPLES

The `pass_mark`, `pass_mark_distance`, `length_min`, and `length_max` fields in
these sample files are set to clearly SYNTHETIC values to demonstrate the optional
routing fields. They are deliberately chosen so the bundled mock/demo runs are NOT
affected: no demo answer scores inside the pass-mark band and none trips the length
bounds. Real deployments must set their own thresholds. Do not treat these values
as real exam policy.