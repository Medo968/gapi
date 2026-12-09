"""T3 — in-memory cache behind the CacheStore protocol. Fix F7.

Written before the implementation. SYNTHETIC plumbing data only (rule 6).
"""

from __future__ import annotations

import pytest

import gapi.hashing as hashing
from gapi.cache import CacheRow, CacheStore, InMemoryCache, restamp
from gapi.hashing import question_cache_key
from gapi.normalize import normalize

pytestmark = pytest.mark.synthetic

LLM = {"model": "mock", "provider": "mock", "prompt_version": "p1"}


def test_in_memory_cache_satisfies_the_protocol():
    assert isinstance(InMemoryCache(), CacheStore)


def test_put_then_get_round_trip(make_grade):
    c = InMemoryCache()
    g = make_grade()
    c.put("k", "النص", g)
    assert c.get("k", "النص") == g
    assert c.hits == 1


def test_missing_key_is_a_miss(make_grade):
    c = InMemoryCache()
    assert c.get("nope", "النص") is None
    assert c.misses == 1


def test_forced_collision_is_rejected_by_string_compare(make_grade):
    """Same key, different text: the row must NOT be served (F7)."""
    c = InMemoryCache()
    c.put("forced", "الحل الأول", make_grade(submission_id="S1"))
    assert c.get("forced", "الحل الأول") is not None
    assert c.get("forced", "الحل الثاني") is None
    assert c.collisions == 1
    assert len(c) == 1


def test_collision_through_a_patched_hasher(make_question, make_grade, monkeypatch):
    monkeypatch.setattr(hashing, "cache_key", lambda *a, **k: "COLLIDED")
    q = make_question("text")
    c = InMemoryCache()

    _, hf_a = normalize("3.5", q)
    _, hf_b = normalize("35", q)
    k_a = question_cache_key(q, hf_a, **LLM)
    k_b = question_cache_key(q, hf_b, **LLM)
    assert k_a == k_b, "hasher should be forced to collide"

    c.put(k_a, hf_a, make_grade(submission_id="S1"))
    assert c.get(k_b, hf_b) is None, "wrong answer must not receive the cached grade"
    assert c.collisions == 1


def test_row_actually_stores_the_text(make_grade):
    """F7 white-box: the row carries hash_form, not just the digest."""
    c = InMemoryCache()
    c.put("k", "النص", make_grade())
    row = c._rows["k"]
    assert isinstance(row, CacheRow)
    assert row.hash_form == "النص"


def test_review_grades_are_refused(make_grade):
    c = InMemoryCache()
    with pytest.raises(ValueError, match="review"):
        c.put("k", "h", make_grade(status="review"))
    assert len(c) == 0
    assert c.refused_review == 1


def test_same_text_overwrites_for_a_teacher_override(make_grade):
    c = InMemoryCache()
    c.put("k", "h", make_grade(score=1.0))
    c.put("k", "h", make_grade(score=1.5, item_ids=["R1", "R2"]))
    assert c.get("k", "h").score == 1.5
    assert len(c) == 1


def test_colliding_put_does_not_evict_the_other_answer(make_grade):
    c = InMemoryCache()
    c.put("k", "h1", make_grade(submission_id="S1"))
    c.put("k", "h2", make_grade(submission_id="S2"))
    assert c.get("k", "h1").submission_id == "S1"
    assert c.get("k", "h2") is None
    assert len(c) == 1
    assert c.refused_collision == 1


def test_len_and_clear(make_grade):
    c = InMemoryCache()
    c.put("a", "ha", make_grade())
    c.put("b", "hb", make_grade())
    assert len(c) == 2
    c.clear()
    assert len(c) == 0


def test_stats_are_reported(make_grade):
    c = InMemoryCache()
    c.put("k", "h", make_grade())
    c.get("k", "h")
    c.get("k", "other")
    c.get("absent", "h")
    s = c.stats()
    assert s["hits"] == 1 and s["collisions"] == 1 and s["misses"] == 1 and s["size"] == 1


def test_restamp_replaces_only_the_submission_id(make_grade):
    g = make_grade(submission_id="S1")
    h = restamp(g, "S2")
    assert h.submission_id == "S2"
    assert g.submission_id == "S1"
    assert h.model_dump(exclude={"submission_id"}) == g.model_dump(exclude={"submission_id"})


# ----------------------------------------------------- T2 + T3 integration ----
def test_two_different_answers_get_two_rows(make_question, make_grade):
    q = make_question("text")
    c = InMemoryCache()
    for raw, sid in (("3.5", "S1"), ("35", "S2")):
        _, hf = normalize(raw, q)
        k = question_cache_key(q, hf, **LLM)
        c.put(k, hf, make_grade(submission_id=sid))
    assert len(c) == 2


def test_same_answer_two_questions_do_not_share(make_question, make_grade):
    c = InMemoryCache()
    q1 = make_question("text")
    q2 = make_question("text", question_id="SYNTHETIC-Q2")
    for q in (q1, q2):
        _, hf = normalize("مرحبا", q)
        c.put(question_cache_key(q, hf, **LLM), hf, make_grade())
    assert len(c) == 2


def test_fold_off_keeps_arabic_variants_apart(make_question, make_grade):
    """F3 end to end: ة and ه must not share a grade while folding is off."""
    q = make_question("text", fold_letters=False)
    c = InMemoryCache()
    a, b = "\u0645\u062f\u0631\u0633\u0629", "\u0645\u062f\u0631\u0633\u0647"
    for raw, sid in ((a, "S1"), (b, "S2")):
        _, hf = normalize(raw, q)
        c.put(question_cache_key(q, hf, **LLM), hf, make_grade(submission_id=sid))
    assert len(c) == 2


def test_fold_on_makes_arabic_variants_share(make_question, make_grade):
    q = make_question("text", fold_letters=True)
    c = InMemoryCache()
    a, b = "\u0645\u062f\u0631\u0633\u0629", "\u0645\u062f\u0631\u0633\u0647"
    _, hf_a = normalize(a, q)
    _, hf_b = normalize(b, q)
    assert hf_a == hf_b
    k = question_cache_key(q, hf_a, **LLM)
    c.put(k, hf_a, make_grade())
    assert c.get(question_cache_key(q, hf_b, **LLM), hf_b) is not None


def test_prompt_change_misses_the_old_row(make_question, make_grade):
    """F6 end to end."""
    q = make_question("text")
    c = InMemoryCache()
    _, hf = normalize("مرحبا", q)
    c.put(question_cache_key(q, hf, **LLM), hf, make_grade())
    new_llm = {**LLM, "prompt_version": "p2"}
    assert c.get(question_cache_key(q, hf, **new_llm), hf) is None


def test_empty_answer_is_cacheable(make_question, make_grade):
    q = make_question("text")
    c = InMemoryCache()
    _, hf = normalize("", q)
    k = question_cache_key(q, hf, **LLM)
    c.put(k, hf, make_grade(item_ids=[], score=0.0))
    assert c.get(k, hf).score == 0.0
