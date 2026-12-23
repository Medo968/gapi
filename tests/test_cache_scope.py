"""Task 5 -- cache scope verification (GAPISP v2.0).

Proof that the Task 3 scope wiring isolates tenants in the cache:

  * different scopes -> different keys; same scope -> the same key
  * "GLOBAL" is shared; legacy scope=None can never collide with a scoped key
  * ExamBoxConfig defaults to tenant_isolated; global_exam is opt-in
  * resolve_exam_box_config records cache_scope provenance in source_map

Integration tests run two Pipelines over one InMemoryCache (no DB). If scope
were dropped from cache_key()'s hash input, the tenant-isolation tests here
would fail: both pipelines would compute the same key and share one row.

SYNTHETIC plumbing data only (rule 6).
"""

from __future__ import annotations

import pytest

from gapi.cache import InMemoryCache
from gapi.exam_box import ExamBoxConfig, resolve_exam_box_config
from gapi.hashing import (
    cache_key,
    grading_config_version,
    question_cache_key,
    question_content_version,
)
from gapi.llm import MockClient
from gapi.normalize import normalize
from gapi.pipeline import Pipeline
from gapi.schema import Question, RubricItem, Submission

pytestmark = pytest.mark.synthetic

# Fixed 6-part key material shared by the cache_key() unit tests.
PARTS = ("EX-SCOPE", "Q1", "v1", "cfg-v1", "content-v1", "same answer")
MODEL = "mock"
PROVIDER = "mock"
ANSWER = "a shared synthetic answer"


def _question() -> Question:
    return Question(
        exam_id="EX-SCOPE",
        question_id="Q1",
        subject="general",
        lang="en",
        text="Explain the concept.",
        rubric_version="v1",
        items=[RubricItem(id="R1", text_ar="\u0634\u0631\u062d", text_en="Explains", points=2.0)],
        calibration=[{"answer": f"cal {i}", "item_ids": []} for i in range(25)],
        profile="text",
        tolerance=0.0,
    )


def _box(tenant_id: str, cache_scope: str) -> ExamBoxConfig:
    """Two boxes differ ONLY in tenant_id and cache_scope; everything else
    (exam_id, provider, model, batch size, ...) is identical by construction."""
    return ExamBoxConfig(exam_id="EX-SCOPE", tenant_id=tenant_id, cache_scope=cache_scope)


def _pipeline(q: Question, box: ExamBoxConfig | None, cache: InMemoryCache) -> Pipeline:
    return Pipeline(
        q,
        MockClient(mode="full"),
        model=MODEL,
        provider=PROVIDER,
        cache=cache,
        exam_box=box,
    )


def _hash_form(q: Question, box: ExamBoxConfig | None = None) -> str:
    """Normalize exactly like Pipeline._grade_inner does for this exam box."""
    _, hash_form = normalize(
        ANSWER,
        q,
        unify_taa_marbuta_in_hash=box.unify_taa_marbuta_in_hash if box is not None else False,
        subject_mode=box.subject_mode if box is not None else None,
    )
    return hash_form


def _sub(sid: str) -> Submission:
    return Submission(submission_id=sid, student_id=f"stu-{sid}", question_id="Q1", answer=ANSWER)


# ------------------------------------------------------- cache_key() units --
def test_different_scopes_produce_different_keys():
    a = cache_key(*PARTS, scope="tenant-a")
    b = cache_key(*PARTS, scope="tenant-b")
    assert a != b, "scope dropped from the hash: tenants would share a cache row"


def test_same_scope_produces_the_same_key():
    assert cache_key(*PARTS, scope="tenant-a") == cache_key(*PARTS, scope="tenant-a")


def test_global_scope_is_shared_and_distinct_from_tenant_scope():
    assert cache_key(*PARTS, scope="GLOBAL") == cache_key(*PARTS, scope="GLOBAL")
    assert cache_key(*PARTS, scope="GLOBAL") != cache_key(*PARTS, scope="tenant-a")


def test_legacy_none_scope_cannot_collide_with_scoped_keys():
    legacy = cache_key(*PARTS, scope=None)
    assert legacy != cache_key(*PARTS, scope="tenant-a")
    assert legacy != cache_key(*PARTS, scope="GLOBAL")
    # scope=None is exactly the documented 6-part hash (no scope element).
    assert legacy == cache_key(*PARTS)


def test_question_cache_key_forwards_scope():
    q = _question()
    hash_form = _hash_form(q)
    args = {"model": MODEL, "provider": PROVIDER, "prompt_version": "p1"}
    a = question_cache_key(q, hash_form, scope="tenant-a", **args)
    b = question_cache_key(q, hash_form, scope="tenant-b", **args)
    legacy = question_cache_key(q, hash_form, **args)
    assert a != b
    assert a != legacy and b != legacy
    cfg = grading_config_version(MODEL, PROVIDER, "p1", q.profile, q.fold_letters)
    content = question_content_version(q)
    assert a == cache_key(
        q.exam_id, q.question_id, q.rubric_version, cfg, content, hash_form, scope="tenant-a"
    )


# --------------------------------------------------- ExamBoxConfig units ----
def test_effective_cache_scope_value():
    isolated = ExamBoxConfig(exam_id="EX-SCOPE", tenant_id="t-a", cache_scope="tenant_isolated")
    assert isolated.effective_cache_scope_value() == "t-a"
    shared = ExamBoxConfig(exam_id="EX-SCOPE", tenant_id="t-a", cache_scope="global_exam")
    assert shared.effective_cache_scope_value() == "GLOBAL"


def test_default_scope_is_tenant_isolated():
    cfg = ExamBoxConfig(exam_id="EX-SCOPE")
    assert cfg.cache_scope == "tenant_isolated"
    assert cfg.effective_cache_scope_value() == "default"


def test_source_map_records_cache_scope_provenance():
    exam = resolve_exam_box_config(
        "EX-SCOPE",
        tenant_id="t-a",
        exam_override={"cache_scope": "global_exam"},
        tenant_default={"cache_scope": "tenant_isolated"},
    )
    assert exam.source_map["cache_scope"] == "exam"
    assert exam.config.cache_scope == "global_exam"

    tenant = resolve_exam_box_config(
        "EX-SCOPE",
        tenant_id="t-a",
        tenant_default={"cache_scope": "global_exam"},
    )
    assert tenant.source_map["cache_scope"] == "tenant"
    assert tenant.config.cache_scope == "global_exam"

    # The value assertion matters: unset fields also map to "global" (a known
    # quirk, Task 12 cleanup), so provenance alone would not prove the layer.
    glob = resolve_exam_box_config(
        "EX-SCOPE",
        tenant_id="t-a",
        global_default={"cache_scope": "global_exam"},
    )
    assert glob.source_map["cache_scope"] == "global"
    assert glob.config.cache_scope == "global_exam"


# ------------------------------------------------- Pipeline integration -----
def test_tenant_isolation_end_to_end():
    """Two tenants, same question/answer/model/provider: two rows, never one.

    Fails if scope is removed from cache_key(): both pipelines would compute
    the same key, tenant B would hit tenant A's row, and only one row exists.
    """
    q = _question()
    box_a = _box("t-a", "tenant_isolated")
    box_b = _box("t-b", "tenant_isolated")
    hash_a = _hash_form(q, box_a)
    hash_b = _hash_form(q, box_b)
    assert hash_a == hash_b  # same answer, same hash_form: only scope can differ

    cache = InMemoryCache()
    pipe_a = _pipeline(q, box_a, cache)
    pipe_b = _pipeline(q, box_b, cache)

    grades_a = pipe_a.grade([_sub("A1")])
    grades_b = pipe_b.grade([_sub("B1")])

    assert grades_a[0].status == "auto" and grades_b[0].status == "auto"
    key_a = pipe_a._key(hash_a)
    key_b = pipe_b._key(hash_b)
    assert key_a != key_b, "scope dropped from the hash: tenants would share a row"
    assert len(cache) == 2 and cache.writes == 2, "each tenant must own its cache entry"
    assert cache.get(key_a, hash_a) is not None
    assert cache.get(key_b, hash_b) is not None
    assert pipe_a.calls == 1 and pipe_b.calls == 1, "tenant B must not hit tenant A's row"


def test_global_exam_opt_in_shares_one_row():
    """Both tenants opt in to global_exam: same scope GLOBAL -> one shared row."""
    q = _question()
    box_a = _box("t-a", "global_exam")
    box_b = _box("t-b", "global_exam")
    hash_form = _hash_form(q, box_a)
    assert hash_form == _hash_form(q, box_b)

    cache = InMemoryCache()
    pipe_a = _pipeline(q, box_a, cache)
    pipe_b = _pipeline(q, box_b, cache)

    pipe_a.grade([_sub("A1")])
    grades_b = pipe_b.grade([_sub("B1")])

    assert pipe_a._key(hash_form) == pipe_b._key(hash_form)
    assert len(cache) == 1 and cache.writes == 1
    assert pipe_a.calls == 1 and pipe_b.calls == 0, "tenant B must reuse the GLOBAL row"
    assert grades_b[0].tier == 0 and "cache_hit" in grades_b[0].flags


def test_mixed_scopes_do_not_share():
    """Tenant A isolated (scope=t-a), tenant B global (scope=GLOBAL): distinct."""
    q = _question()
    box_a = _box("t-a", "tenant_isolated")
    box_b = _box("t-b", "global_exam")
    hash_form = _hash_form(q, box_a)
    assert hash_form == _hash_form(q, box_b)

    cache = InMemoryCache()
    pipe_a = _pipeline(q, box_a, cache)
    pipe_b = _pipeline(q, box_b, cache)

    pipe_a.grade([_sub("A1")])
    pipe_b.grade([_sub("B1")])

    key_a = pipe_a._key(hash_form)
    key_b = pipe_b._key(hash_form)
    assert key_a != key_b
    assert len(cache) == 2 and cache.writes == 2
    assert pipe_b.calls == 1, "GLOBAL must not hit a tenant-isolated row"
    args = {"model": MODEL, "provider": PROVIDER, "prompt_version": pipe_a.prompt_version}
    assert key_a == question_cache_key(q, hash_form, scope="t-a", **args)
    assert key_b == question_cache_key(q, hash_form, scope="GLOBAL", **args)


def test_legacy_pipeline_without_exam_box_keeps_the_six_part_hash():
    """No exam_box -> scope=None -> the pre-Task-3 6-part key, old rows reachable."""
    q = _question()
    hash_form = _hash_form(q)
    cache = InMemoryCache()
    pipe = _pipeline(q, None, cache)

    assert pipe._effective_scope() is None
    cfg = grading_config_version(MODEL, PROVIDER, pipe.prompt_version, q.profile, q.fold_letters)
    content = question_content_version(q)
    expected = cache_key(
        q.exam_id, q.question_id, q.rubric_version, cfg, content, hash_form, scope=None
    )
    assert pipe._key(hash_form) == expected

    pipe.grade([_sub("L1")])
    assert cache.get(expected, hash_form) is not None, "legacy rows stay reachable"
