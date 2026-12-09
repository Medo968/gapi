"""T3 — cache key derivation. Fixes F6 (config in the key) and F3 (fold flag).

Written before the implementation. SYNTHETIC plumbing data only (rule 6).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from gapi.hashing import cache_key, grading_config_version, question_cache_key

pytestmark = pytest.mark.synthetic

BASE = ["EXAM-1", "Q-1", "v1", "cfg-1", "answer text"]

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
    parts = ["EXAM-1", "Q-1", "v1", "cfg-1", "نص عربي"]
    preimage = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert cache_key(*parts) == hashlib.sha256(preimage).hexdigest()


@pytest.mark.parametrize("idx", range(5))
def test_any_key_part_changing_changes_the_key(idx):
    changed = list(BASE)
    changed[idx] = changed[idx] + "-X"
    assert cache_key(*BASE) != cache_key(*changed)


def test_part_order_matters():
    assert cache_key("A", "B", "v1", "cfg", "x") != cache_key("B", "A", "v1", "cfg", "x")


def test_separator_in_a_value_cannot_forge_a_key():
    assert cache_key("E|X", "Q", "v1", "cfg", "ans") != cache_key("E", "X|Q", "v1", "cfg", "ans")


def test_quotes_in_a_value_cannot_forge_a_key():
    assert cache_key('E"', "Q", "v1", "cfg", "ans") != cache_key("E", '"Q', "v1", "cfg", "ans")


def test_empty_hash_form_is_a_valid_key_part():
    assert len(cache_key("E", "Q", "v1", "cfg", "")) == 64
    assert cache_key("E", "Q", "v1", "cfg", "") != cache_key("E", "Q", "v1", "cfg", " ")


def test_unicode_hash_form_is_stable():
    a = cache_key("E", "Q", "v1", "cfg", "مدرسة")
    b = cache_key("E", "Q", "v1", "cfg", "مدرسة")
    assert a == b
    assert a != cache_key("E", "Q", "v1", "cfg", "مدرسه")


def test_lone_surrogate_does_not_crash_the_hasher():
    a = cache_key("E", "Q", "v1", "cfg", "\ud800")
    b = cache_key("E", "Q", "v1", "cfg", "\ud801")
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
    assert cache_key("E", "Q", "v1", a, "x") != cache_key("E", "Q", "v1", b, "x"), field


def test_prompt_version_change_invalidates_the_key():
    """F6 headline: a prompt change must never serve a stale grade."""
    k1 = cache_key("E", "Q", "v1", grading_config_version(**CFG), "x")
    k2 = cache_key("E", "Q", "v1", grading_config_version(**{**CFG, "prompt_version": "p2"}), "x")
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
    assert question_cache_key(q, "3.5", model="mock", provider="mock", prompt_version="p1") == cache_key(
        q.exam_id, q.question_id, q.rubric_version, cfg, "3.5"
    )


def test_rubric_version_change_changes_the_question_key(make_question):
    args = {"model": "mock", "provider": "mock", "prompt_version": "p1"}
    q1 = make_question("text")
    q2 = make_question("text", rubric_version="v2")
    assert question_cache_key(q1, "x", **args) != question_cache_key(q2, "x", **args)
