"""G5 - subject-scoped gate, repeatable --question, subject on Question.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from evals.metrics import GoldError
from evals.run_eval import run_gold
from gapi.hashing import question_cache_key

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "evals" / "injection.jsonl"


def _gold_rows(qid, n, split="test", items=("R1", "R2")):
    return [
        {"question_id": qid, "answer": f"answer-{qid}-{i}",
         "teacher_item_ids": list(items), "split": split}
        for i in range(n)
    ]


def _write(tmp_path, rows):
    p = tmp_path / "gold.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def _args(gold_path, **overrides):
    base = dict(
        question=None, gold=str(gold_path), split="test", tolerance=None,
        provider="ollama", model=None, num_ctx=8192, mock=True, mock_mode="full",
        plumbing=False, injection_only=False, batch_sizes="20", batch_size=20,
        certify_real_teacher_gold=False, pass_mark=None, pass_mark_distance=None,
        length_min=None, length_max=None, overwrite_partial=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_question_subject_defaults_to_none(make_question):
    q = make_question("text")
    assert q.subject is None


def test_question_subject_can_be_set(make_question):
    q = make_question("text", subject="chemistry")
    assert q.subject == "chemistry"


def test_subject_does_not_affect_cache_key(make_question):
    a = make_question("text")
    b = make_question("text", subject="chemistry")
    ka = question_cache_key(a, "hash-form", model="m", provider="p", prompt_version="p1")
    kb = question_cache_key(b, "hash-form", model="m", provider="p", prompt_version="p1")
    assert ka == kb, "subject must not be part of the cache key"


def test_load_gold_multi_matches_rows_by_question_id(tmp_path, make_question):
    from evals.metrics import load_gold_multi
    qa = make_question("text", question_id="QA")
    qb = make_question("text", question_id="QB")
    rows = _gold_rows("QA", 2) + _gold_rows("QB", 2)
    p = _write(tmp_path, rows)
    loaded = load_gold_multi(p, {"QA": qa, "QB": qb})
    assert len(loaded) == 4
    counts = {}
    for r in loaded:
        counts[r["question_id"]] = counts.get(r["question_id"], 0) + 1
    assert counts == {"QA": 2, "QB": 2}


def test_load_gold_multi_errors_on_unknown_question(tmp_path, make_question):
    from evals.metrics import load_gold_multi
    qa = make_question("text", question_id="QA")
    rows = _gold_rows("QA", 1) + _gold_rows("ZZ", 1)
    p = _write(tmp_path, rows)
    with pytest.raises(GoldError, match="question_id"):
        load_gold_multi(p, {"QA": qa})


def test_controls_in_injection_corpus_carry_question_id():
    controls = []
    for line in CORPUS.read_text("utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "control":
            controls.append(row)
    assert controls, "corpus must have positive controls"
    for c in controls:
        assert "question_id" in c, f"{c['id']} has no question_id"
        assert c["question_id"] == "SAMPLE-AR-Q1", c["id"]


def test_two_questions_same_subject_pool_to_300_threshold(tmp_path, make_question):
    qa = make_question("text", question_id="QA", subject="chem")
    qb = make_question("text", question_id="QB", subject="chem")
    rows = _gold_rows("QA", 150) + _gold_rows("QB", 150)
    p = _write(tmp_path, rows)
    args = _args(p, split="test", batch_size=20, batch_sizes="20")
    result = run_gold({"QA": qa, "QB": qb}, args)
    assert "verdicts" in result
    assert result["verdicts"]["chem"] != "NOT MET (insufficient test answers)"
    assert result["subjects"]["chem"]["n"] == 300


def test_two_questions_different_subjects_each_below_300_fail(tmp_path, make_question):
    qa = make_question("text", question_id="QA", subject="chem")
    qb = make_question("text", question_id="QB", subject="bio")
    rows = _gold_rows("QA", 100) + _gold_rows("QB", 100)
    p = _write(tmp_path, rows)
    args = _args(p, split="test", batch_size=20, batch_sizes="20")
    result = run_gold({"QA": qa, "QB": qb}, args)
    assert result["verdicts"]["chem"] == "NOT MET (insufficient test answers)"
    assert result["verdicts"]["bio"] == "NOT MET (insufficient test answers)"


def test_question_without_subject_is_its_own_subject(tmp_path, make_question):
    q = make_question("text", question_id="QONLY")
    rows = _gold_rows("QONLY", 50)
    p = _write(tmp_path, rows)
    args = _args(p, split="test", batch_size=20, batch_sizes="20")
    result = run_gold({"QONLY": q}, args)
    assert "QONLY" in result["subjects"]
    assert result["verdicts"]["QONLY"] == "NOT MET (insufficient test answers)"
