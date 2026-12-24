"""Task 9 -- persistent overrides, chunked backfill, audit lineage.
SYNTHETIC only (rule 6).
"""
from __future__ import annotations

import sqlite3

import pytest

from gapi import store as store_mod
from gapi.cache import InMemoryCache
from gapi.cache_store import SqliteCacheStore
from gapi.hashing import question_cache_key
from gapi.overrides import (
    OverrideResult,
    apply_override,
    backfill_all_pending,
    backfill_override,
    build_override_grade,
    main as overrides_main,
)
from gapi.schema import Grade, Submission
from gapi.store import InMemorySubmissionStore, SqliteStore, open_store

pytestmark = pytest.mark.synthetic


def _grade(sid, rubric_version="v1", item_ids=None, score=1.0, reason="synthetic"):
    return Grade(
        submission_id=sid,
        item_ids=item_ids or ["R1"],
        score=score,
        max_score=1.5,
        reason=reason,
        tier=1,
        status="auto",
        flags=[],
        model="mock",
        provider="mock",
        prompt_version="p1",
        rubric_version=rubric_version,
    )


def _sub(sid, qid="Q1", answer="synthetic answer"):
    return Submission(submission_id=sid, student_id="stu", question_id=qid, answer=answer)


def _seed_inmemory(store, question, tenant="t-a", n=1, hash_form="shared_hash"):
    q = question.model_copy(update={"tenant_id": tenant})
    store.save_question(tenant, q)
    sids = []
    for i in range(n):
        sid = f"S{i:04d}"
        store.enqueue(_sub(sid, q.question_id))
        store._tenant[sid] = tenant
        store._hash_forms[sid] = hash_form
        store._grades[sid] = _grade(sid, q.rubric_version)
        store._status[sid] = "auto"
        sids.append(sid)
    return sids


# ---- migration 10 ----
def test_migration_10_fresh_sqlite():
    store = open_store(":memory:")
    conn = store.conn
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "overrides" in tables
    cols = {r[1] for r in conn.execute("PRAGMA table_info(submissions)").fetchall()}
    assert "hash_form" in cols
    indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
    assert "idx_submissions_q_hash" in indexes
    assert "idx_overrides_lookup" in indexes
    assert "idx_overrides_backfill" in indexes


def test_migration_10_on_existing_db_at_v9(monkeypatch):
    conn = sqlite3.connect(":memory:")
    real = store_mod.MIGRATIONS
    migrations_1_to_9 = tuple(m for m in real if m[0] != 10)
    monkeypatch.setattr(store_mod, "MIGRATIONS", migrations_1_to_9)
    store_mod.apply_migrations(conn)
    applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    assert 9 in applied and 10 not in applied
    monkeypatch.setattr(store_mod, "MIGRATIONS", real)
    store_mod.apply_migrations(conn)
    applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    assert 10 in applied
    conn.close()


# ---- save/get/list overrides ----
def test_save_get_override_roundtrip(make_question):
    q = make_question("text")
    for store in [InMemorySubmissionStore(), open_store(":memory:")]:
        rec = {
            "tenant_id": "t-a", "exam_id": q.exam_id, "question_id": q.question_id,
            "rubric_version": q.rubric_version, "answer_hash": "h1",
            "cache_key": "k1", "old_item_ids": None, "new_item_ids": ["R1"],
            "teacher_id": "T-1", "reason": "re-marked",
            "backfill_status": "pending", "backfill_progress": 0, "backfill_total": None,
        }
        oid = store.save_override(rec)
        assert isinstance(oid, int)
        got = store.get_override(oid)
        assert got is not None
        assert got["tenant_id"] == "t-a"
        assert got["question_id"] == q.question_id
        assert got["new_item_ids"] == ["R1"]
        assert got["teacher_id"] == "T-1"
        assert got["backfill_status"] == "pending"


def test_list_overrides_filters(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    for i, (tenant, qid, status) in enumerate([
        ("t-a", "Q1", "pending"), ("t-a", "Q2", "completed"),
        ("t-b", "Q1", "pending"),
    ]):
        store.save_override({
            "tenant_id": tenant, "exam_id": q.exam_id, "question_id": qid,
            "rubric_version": "v1", "answer_hash": f"h{i}", "cache_key": f"k{i}",
            "old_item_ids": None, "new_item_ids": ["R1"],
            "teacher_id": "T", "reason": "r",
            "backfill_status": status, "backfill_progress": 0, "backfill_total": None,
        })
    assert len(store.list_overrides()) == 3
    assert len(store.list_overrides(tenant_id="t-a")) == 2
    assert len(store.list_overrides(tenant_id="t-b")) == 1
    assert len(store.list_overrides(question_id="Q1")) == 2
    assert len(store.list_overrides(status="pending")) == 2
    assert len(store.list_overrides(tenant_id="t-a", status="completed")) == 1


# ---- set_submission_hash_forms ----
def test_set_submission_hash_forms_bulk(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.save_question("t-a", q)
    for i in range(5):
        store.enqueue(_sub(f"S{i}", q.question_id))
        store._tenant[f"S{i}"] = "t-a"
    mapping = {f"S{i}": f"hash_{i}" for i in range(5)}
    mapping["UNKNOWN"] = "hash_x"
    count = store.set_submission_hash_forms(mapping)
    assert count == 5
    assert store._hash_forms["S0"] == "hash_0"
    assert "UNKNOWN" not in store._hash_forms


# ---- find_grade_submission_ids_for_override ----
def test_find_grade_submission_ids_for_override(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.save_question("t-a", q)

    # Matching: correct tenant, question, rubric_version, hash_form
    for i in range(3):
        sid = f"M{i}"
        store.enqueue(_sub(sid, q.question_id))
        store._tenant[sid] = "t-a"
        store._hash_forms[sid] = "target_hash"
        store._grades[sid] = _grade(sid, q.rubric_version)
        store._status[sid] = "auto"

    # Non-matching: different rubric_version
    store.enqueue(_sub("V2", q.question_id))
    store._tenant["V2"] = "t-a"
    store._hash_forms["V2"] = "target_hash"
    store._grades["V2"] = _grade("V2", "v2")
    store._status["V2"] = "auto"

    # Non-matching: different hash_form
    store.enqueue(_sub("HF", q.question_id))
    store._tenant["HF"] = "t-a"
    store._hash_forms["HF"] = "other_hash"
    store._grades["HF"] = _grade("HF", q.rubric_version)
    store._status["HF"] = "auto"

    # Non-matching: NULL hash_form
    store.enqueue(_sub("NH", q.question_id))
    store._tenant["NH"] = "t-a"
    store._grades["NH"] = _grade("NH", q.rubric_version)
    store._status["NH"] = "auto"

    # Non-matching: different tenant
    store.save_question("t-b", q)
    store.enqueue(_sub("TB", q.question_id))
    store._tenant["TB"] = "t-b"
    store._hash_forms["TB"] = "target_hash"
    store._grades["TB"] = _grade("TB", q.rubric_version)
    store._status["TB"] = "auto"

    ids = store.find_grade_submission_ids_for_override(
        "t-a", q.question_id, q.rubric_version, "target_hash",
    )
    assert sorted(ids) == ["M0", "M1", "M2"]
    assert "V2" not in ids
    assert "HF" not in ids
    assert "NH" not in ids
    assert "TB" not in ids

    # Cursor pagination: after M1 returns only M2
    ids_after = store.find_grade_submission_ids_for_override(
        "t-a", q.question_id, q.rubric_version, "target_hash",
        after_submission_id="M1",
    )
    assert ids_after == ["M2"]

    # Sort order is ascending
    assert ids == sorted(ids)


# ---- backfill_grades_batch ----
def test_backfill_grades_batch(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    sids = _seed_inmemory(store, q, n=5)
    # Add a non-target grade that should NOT be updated
    store.enqueue(_sub("OTHER", q.question_id))
    store._tenant["OTHER"] = "t-a"
    store._grades["OTHER"] = _grade("OTHER", "v2", reason="original")
    store._status["OTHER"] = "auto"

    updated = store.backfill_grades_batch(
        sids, new_item_ids=["R1", "R2"], new_score=1.5, new_reason="overridden",
    )
    assert updated == 5
    for sid in sids:
        g = store.get_grade(sid)
        assert g.item_ids == ["R1", "R2"]
        assert g.score == 1.5
        assert g.reason == "overridden"
        assert g.status == "auto"
    other = store.get_grade("OTHER")
    assert other.item_ids == ["R1"]
    assert other.reason == "original"


def _apply_pending(store, q, hash_form="shared_hash", tenant="t-a"):
    q_t = q.model_copy(update={"tenant_id": tenant})
    cache = InMemoryCache()
    result = apply_override(
        store, cache, q_t,
        hash_form=hash_form,
        item_ids=["R1", "R2"],
        teacher_id="T-9",
        reason="re-marked",
        model="mock",
        provider="mock",
        prompt_version="p1",
        trigger_backfill=False,
    )
    return result.override_id


# ---- chunking: 2500 rows in 3 batches ----
def test_chunking_2500(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    _seed_inmemory(store, q, n=2500, hash_form="big_hash")
    oid = _apply_pending(store, q, hash_form="big_hash")

    # Track batch calls
    batch_calls = []
    orig = store.backfill_grades_batch
    def tracking(*args, **kwargs):
        batch_calls.append(len(args[0]))
        return orig(*args, **kwargs)
    store.backfill_grades_batch = tracking

    result = backfill_override(store, None, oid, chunk_size=1000)
    assert result.backfill_status == "completed"
    assert result.backfill_total == 2500
    assert batch_calls == [1000, 1000, 500]

    rec = store.get_override(oid)
    assert rec["backfill_progress"] == 2500
    assert rec["backfill_total"] == 2500
    assert rec["backfill_completed_at"] is not None


# ---- idempotency ----
def test_backfill_idempotent(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    _seed_inmemory(store, q, n=3)
    oid = _apply_pending(store, q)

    r1 = backfill_override(store, None, oid)
    assert r1.backfill_status == "completed"
    assert r1.backfill_total == 3

    # Second call is a no-op
    grades_before = {sid: store.get_grade(sid).model_dump() for sid in store._grades}
    r2 = backfill_override(store, None, oid)
    assert r2.backfill_status == "completed"
    grades_after = {sid: store.get_grade(sid).model_dump() for sid in store._grades}
    assert grades_before == grades_after


# ---- resumability ----
def test_backfill_resumable(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    sids = _seed_inmemory(store, q, n=2500, hash_form="resume_hash")
    oid = _apply_pending(store, q, hash_form="resume_hash")

    # Simulate a crash at progress=500: manually backfill first 500 and set state
    first_500 = sids[:500]
    store.backfill_grades_batch(first_500, new_item_ids=["R1", "R2"], new_score=1.5, new_reason="overridden")
    store.update_override_progress(oid, status="running", progress=500, total=None)

    # backfill_override completes all 2500 rows (idempotent re-processing of first 500)
    result = backfill_override(store, None, oid, chunk_size=1000)
    assert result.backfill_status == "completed"
    assert result.backfill_total == 2500
    rec = store.get_override(oid)
    assert rec["backfill_progress"] == 2500


# ---- cache update: InMemoryCache ----
def test_apply_override_updates_inmemory_cache(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.save_question("t-a", q)
    cache = InMemoryCache()
    result = apply_override(
        store, cache, q,
        hash_form="cache_hash",
        item_ids=["R1"],
        teacher_id="T-9",
        reason="test",
        model="mock", provider="mock", prompt_version="p1",
        trigger_backfill=False,
    )
    assert result.cache_updated is True
    got = cache.get(result.cache_key, "cache_hash")
    assert got is not None
    assert got.flags == ["teacher_override"]
    assert got.item_ids == ["R1"]


# ---- cache update: SqliteCacheStore ----
def test_apply_override_updates_sqlite_cache(make_question):
    q = make_question("text")
    store = open_store(":memory:")
    store.save_question("t-a", q)
    cache = SqliteCacheStore(store.conn)
    result = apply_override(
        store, cache, q,
        hash_form="sqlite_hash",
        item_ids=["R2"],
        teacher_id="T-9",
        reason="test",
        model="mock", provider="mock", prompt_version="p1",
        trigger_backfill=False,
    )
    assert result.cache_updated is True
    got = cache.get(result.cache_key, "sqlite_hash")
    assert got is not None
    assert got.item_ids == ["R2"]
    assert got.flags == ["teacher_override"]


# ---- non-matching grades untouched ----
def test_non_matching_grades_untouched(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.save_question("t-a", q)

    # Matching v1 grades
    for i in range(3):
        sid = f"V1_{i}"
        store.enqueue(_sub(sid, q.question_id))
        store._tenant[sid] = "t-a"
        store._hash_forms[sid] = "match_hash"
        store._grades[sid] = _grade(sid, "v1", reason="original")
        store._status[sid] = "auto"

    # Non-matching v2 grades
    for i in range(2):
        sid = f"V2_{i}"
        store.enqueue(_sub(sid, q.question_id))
        store._tenant[sid] = "t-a"
        store._hash_forms[sid] = "match_hash"
        store._grades[sid] = _grade(sid, "v2", reason="original")
        store._status[sid] = "auto"

    v2_before = {sid: store.get_grade(sid).model_dump() for sid in ["V2_0", "V2_1"]}

    oid = _apply_pending(store, q, hash_form="match_hash")
    result = backfill_override(store, None, oid)
    assert result.backfill_status == "completed"
    assert result.backfill_total == 3

    # v1 grades updated
    from gapi.scoring import reason_text, awarded_items
    expected_ids = awarded_items(q, ["R1", "R2"])
    expected_reason = reason_text(q, expected_ids)
    for i in range(3):
        g = store.get_grade(f"V1_{i}")
        assert g.item_ids == list(expected_ids)
        assert g.reason == expected_reason

    # v2 grades byte-identical
    for sid, before in v2_before.items():
        assert store.get_grade(sid).model_dump() == before


# ---- build_override_grade ----
def test_build_override_grade(make_question):
    q = make_question("text", lang="ar")
    g = build_override_grade(q, ["R1"], model="m", provider="p", prompt_version="v")
    assert g.tier == 0
    assert g.status == "auto"
    assert g.flags == ["teacher_override"]
    assert g.item_ids == ["R1"]
    assert g.score == 1.0
    assert g.max_score == 1.5
    assert g.rubric_version == q.rubric_version
    assert g.reason  # non-empty, Arabic rubric should produce Arabic reason


# ---- end-to-end ----
def test_end_to_end_flow(make_question):
    from gapi.llm import MockClient
    from gapi.pipeline import Pipeline
    from gapi.pipeline import PipelineConfig

    q = make_question("text").model_copy(update={"tenant_id": "t-a"})
    store = open_store(":memory:")
    store.save_question("t-a", q)

    # Grade via Pipeline
    sub = _sub("E2E_S1", q.question_id)
    store.enqueue_checked(sub, tenant_id="t-a", content_hash=None)
    pipe = Pipeline(
        q, MockClient(mode="full"),
        model="mock", provider="mock",
        config=PipelineConfig(batch_size=20, allow_small=True),
    )
    grades = pipe.grade([sub])
    assert grades[0].status == "auto"
    store.save_grade(grades[0])

    # Worker-style: record hash_forms
    hf_map = pipe.hash_forms_by_submission()
    assert "E2E_S1" in hf_map
    store.set_submission_hash_forms(hf_map)

    # Verify hash_form was recorded
    hash_form = store._hash_forms.get("E2E_S1") if hasattr(store, "_hash_forms") else None
    if hash_form is None:
        # For SqliteStore, read from DB
        row = store.conn.execute(
            "SELECT hash_form FROM submissions WHERE submission_id = ?", ("E2E_S1",)
        ).fetchone()
        hash_form = row[0] if row else None
    assert hash_form is not None

    # Apply override for that hash_form
    cache = SqliteCacheStore(store.conn)
    result = apply_override(
        store, cache, q,
        hash_form=hash_form,
        item_ids=["R2"],
        teacher_id="T-9",
        reason="corrected",
        model="mock", provider="mock", prompt_version="p1",
    )
    assert result.backfill_status == "completed"
    assert result.backfill_total == 1

    # Grade table updated
    g = store.get_grade("E2E_S1")
    assert g.item_ids == ["R2"]
    assert g.flags == ["teacher_override"]

    # Cache updated
    cached = cache.get(result.cache_key, hash_form)
    assert cached is not None
    assert cached.item_ids == ["R2"]

    # Override row completed
    rec = store.get_override(result.override_id)
    assert rec["backfill_status"] == "completed"
    assert rec["backfill_progress"] == 1


# ---- CLI smoke ----
def test_cli_smoke(make_question, tmp_path, monkeypatch):
    q = make_question("text")
    db_path = str(tmp_path / "cli_test.db")
    store = open_store(db_path)
    store.save_question("t-a", q)
    # Seed a submission so backfill has something
    store.enqueue(_sub("CLI_S1", q.question_id))
    store.conn.execute(
        "UPDATE submissions SET tenant_id = 't-a', hash_form = 'cli_hash' WHERE submission_id = 'CLI_S1'"
    )
    store.conn.commit()
    store.save_grade(_grade("CLI_S1", q.rubric_version))
    store.conn.close()

    monkeypatch.setenv("GAPI_STORE_PATH", db_path)
    monkeypatch.setenv("GAPI_PROVIDER", "mock")

    # apply
    rc = overrides_main([
        "apply", "--tenant", "t-a", "--question", q.question_id,
        "--hash-form", "cli_hash", "--new-items", "R1,R2",
        "--teacher", "T-9", "--reason", "cli test",
        "--model", "mock", "--provider", "mock", "--prompt-version", "p1",
    ])
    assert rc == 0

    # list
    rc = overrides_main(["list", "--tenant", "t-a"])
    assert rc == 0

    # backfill-all
    rc = overrides_main(["backfill-all"])
    assert rc == 0


# ---- apply_override validation ----
def test_apply_override_validation(make_question):
    q = make_question("text")
    store = InMemorySubmissionStore()
    store.save_question("t-a", q)
    cache = InMemoryCache()

    with pytest.raises(ValueError):
        apply_override(
            store, cache, q, hash_form="h", item_ids=["R1"],
            teacher_id="", reason="valid",
            model="m", provider="p", prompt_version="v",
        )
    with pytest.raises(ValueError):
        apply_override(
            store, cache, q, hash_form="h", item_ids=["R1"],
            teacher_id="T", reason="",
            model="m", provider="p", prompt_version="v",
        )


# ---- apply_override with unknown hash_form ----
def test_apply_override_unknown_hash_form(make_question):
    q = make_question("text").model_copy(update={"tenant_id": "t-a"})
    store = InMemorySubmissionStore()
    store.save_question("t-a", q)
    cache = InMemoryCache()
    result = apply_override(
        store, cache, q,
        hash_form="never_graded_hash",
        item_ids=["R1"],
        teacher_id="T-9",
        reason="override before grading",
        model="mock", provider="mock", prompt_version="p1",
    )
    assert result.backfill_status == "completed"
    assert result.backfill_total == 0
    assert result.cache_updated is True
