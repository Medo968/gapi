"""T3 — cache key derivation. Fixes F6 (config in the key) and F3 (fold flag).

Written before the implementation. SYNTHETIC plumbing data only (rule 6).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from gapi.hashing import cache_key, grading_config_version, question_cache_key

pytestmark = pytest.mark.synthetic

BASE = ["EXAM-1", "Q-1", "v1", "cfg-1", "content-1", "answer text"]

CFG = {
    "model": "deepseek/deepseek-v4.1-flash",
    "provider": "together",
    "prompt_version": "p1",
    "profile": "text",
    "fold_letters": False,
}


def test_key_is_sha256_hex():
    k = cache_key(*BASE)
    assert len(k) == 64
    assert all(c in "0123456789abcdef" for c in k)


def test_key_is_deterministic():
    assert cache_key(*BASE) == cache_key(*BASE)


def test_key_matches_the_documented_serialization():
    parts = ["EXAM-1", "Q-1", "v1", "cfg-1", "content", "نص عربي"]
    preimage = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert cache_key(*parts) == hashlib.sha256(preimage).hexdigest()


@pytest.mark.parametrize("idx", range(6))
def test_any_key_part_changing_changes_the_key(idx):
    changed = list(BASE)
    changed[idx] = changed[idx] + "-X"
    assert cache_key(*BASE) != cache_key(*changed)


def test_part_order_matters():
    assert cache_key("A", "B", "v1", "cfg", "content", "x") != cache_key("B", "A", "v1", "cfg", "content", "x")


def test_separator_in_a_value_cannot_forge_a_key():
    assert cache_key("E|X", "Q", "v1", "cfg", "content", "ans") != cache_key("E", "X|Q", "v1", "cfg", "content", "ans")


def test_quotes_in_a_value_cannot_forge_a_key():
    assert cache_key('E"', "Q", "v1", "cfg", "content", "ans") != cache_key("E", '"Q', "v1", "cfg", "content", "ans")


def test_empty_hash_form_is_a_valid_key_part():
    assert len(cache_key("E", "Q", "v1", "cfg", "content", "")) == 64
    assert cache_key("E", "Q", "v1", "cfg", "content", "") != cache_key("E", "Q", "v1", "cfg", "content", " ")


def test_unicode_hash_form_is_stable():
    a = cache_key("E", "Q", "v1", "cfg", "content", "مدرسة")
    b = cache_key("E", "Q", "v1", "cfg", "content", "مدرسة")
    assert a == b
    assert a != cache_key("E", "Q", "v1", "cfg", "content", "مدرسه")


def test_lone_surrogate_does_not_crash_the_hasher():
    a = cache_key("E", "Q", "v1", "cfg", "content", "\ud800")
    b = cache_key("E", "Q", "v1", "cfg", "content", "\ud801")
    assert a != b


# ------------------------------------------------- grading_config_version -----
@pytest.mark.parametrize(
    "field,new",
    [
        ("model", "some/other-model"),
        ("provider", "openai"),
        ("prompt_version", "p2"),
        ("profile", "math"),
        ("fold_letters", True),
    ],
)
def test_any_config_part_changes_version_and_key(field, new):
    a = grading_config_version(**CFG)
    other = dict(CFG)
    other[field] = new
    b = grading_config_version(**other)
    assert a != b, field
    assert cache_key("E", "Q", "v1", a, "content", "x") != cache_key("E", "Q", "v1", b, "content", "x"), field


def test_prompt_version_change_invalidates_the_key():
    """F6 headline: a prompt change must never serve a stale grade."""
    k1 = cache_key("E", "Q", "v1", grading_config_version(**CFG), "content", "x")
    k2 = cache_key("E", "Q", "v1", grading_config_version(**{**CFG, "prompt_version": "p2"}), "content", "x")
    assert k1 != k2


def test_strict_and_math_are_distinct_configs():
    a = grading_config_version(**{**CFG, "profile": "strict"})
    b = grading_config_version(**{**CFG, "profile": "math"})
    assert a != b


def test_config_version_is_deterministic():
    assert grading_config_version(**CFG) == grading_config_version(**CFG)


# ------------------------------------------------------ question_cache_key ----
def test_question_cache_key_reads_profile_and_fold_from_the_question(make_question):
    args = {"model": "mock", "provider": "mock", "prompt_version": "p1"}
    plain = make_question("text", fold_letters=False)
    folded = make_question("text", fold_letters=True)
    mathy = make_question("math", fold_letters=False)
    keys = {
        question_cache_key(q, "نص", **args)
        for q in (plain, folded, mathy)
    }
    assert len(keys) == 3


def test_question_cache_key_matches_manual_composition(make_question):
    q = make_question("math", fold_letters=True)
    cfg = grading_config_version("mock", "mock", "p1", "math", True)
    from gapi.hashing import question_content_version
    content = question_content_version(q)
    assert question_cache_key(q, "3.5", model="mock", provider="mock", prompt_version="p1") == cache_key(
        q.exam_id, q.question_id, q.rubric_version, cfg, content, "3.5"
    )


def test_rubric_version_change_changes_the_question_key(make_question):
    args = {"model": "mock", "provider": "mock", "prompt_version": "p1"}
    q1 = make_question("text")
    q2 = make_question("text", rubric_version="v2")
    assert question_cache_key(q1, "x", **args) != question_cache_key(q2, "x", **args)




# -------------------------------------------- C7 question content version ----
ARGS = {"model": "mock", "provider": "mock", "prompt_version": "p1"}


def _two_items(r1_text="item one", r1_points=1, r2_text="item two", r2_points=0.5):
    return [
        {"id": "R1", "text_ar": r1_text, "text_en": r1_text, "points": r1_points},
        {"id": "R2", "text_ar": r2_text, "text_en": r2_text, "points": r2_points},
    ]


def _cal_rows(prefix="answer", swap=False):
    rows = []
    for i in range(1, 26):
        if swap:
            ids = ["R1", "R2"] if i % 2 else ["R1"]
        else:
            ids = ["R1"] if i % 2 else ["R1", "R2"]
        rows.append({"answer": f"{prefix} {i}", "item_ids": ids})
    return rows


def test_question_text_change_changes_the_key(make_question):
    q1 = make_question("text", text="original question")
    q2 = make_question("text", text="changed question")
    assert question_cache_key(q1, "x", **ARGS) != question_cache_key(q2, "x", **ARGS)


def test_rubric_item_text_change_changes_the_key(make_question):
    q1 = make_question("text", items=_two_items())
    q2 = make_question("text", items=_two_items(r1_text="item one edited"))
    assert question_cache_key(q1, "x", **ARGS) != question_cache_key(q2, "x", **ARGS)


def test_rubric_item_points_change_changes_the_key(make_question):
    q1 = make_question("text", items=_two_items())
    q2 = make_question("text", items=_two_items(r1_points=2))
    assert question_cache_key(q1, "x", **ARGS) != question_cache_key(q2, "x", **ARGS)


def test_calibration_answer_change_changes_the_key(make_question):
    q1 = make_question("text", calibration=_cal_rows("setA"))
    q2 = make_question("text", calibration=_cal_rows("setB"))
    assert question_cache_key(q1, "x", **ARGS) != question_cache_key(q2, "x", **ARGS)


def test_calibration_item_ids_change_changes_the_key(make_question):
    q1 = make_question("text", calibration=_cal_rows(swap=False))
    q2 = make_question("text", calibration=_cal_rows(swap=True))
    assert question_cache_key(q1, "x", **ARGS) != question_cache_key(q2, "x", **ARGS)


def test_reordering_rubric_items_leaves_key_unchanged(make_question):
    items = _two_items()
    q1 = make_question("text", items=items)
    q2 = make_question("text", items=list(reversed(items)))
    assert question_cache_key(q1, "x", **ARGS) == question_cache_key(q2, "x", **ARGS)


def test_reordering_calibration_leaves_key_unchanged(make_question):
    cal = _cal_rows()
    q1 = make_question("text", calibration=cal)
    q2 = make_question("text", calibration=list(reversed(cal)))
    assert question_cache_key(q1, "x", **ARGS) == question_cache_key(q2, "x", **ARGS)


def test_identical_content_gives_identical_key_across_processes(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    from gapi.rubric import load_question

    repo_root = Path(__file__).resolve().parents[1]
    sample_path = repo_root / "samples" / "question_ar.json"
    q = load_question(str(sample_path))
    in_process = question_cache_key(q, "x", **ARGS)

    script = tmp_path / "c7_key_check.py"
    script.write_text(
        "import sys\n"
        "sys.path.insert(0, " + repr(str(repo_root)) + ")\n"
        "from gapi.rubric import load_question\n"
        "from gapi.hashing import question_cache_key\n"
        "q = load_question(" + repr(str(sample_path)) + ")\n"
        "print(question_cache_key(q, 'x', model='mock', provider='mock', prompt_version='p1'))\n",
        encoding="utf-8",
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == in_process