"""Task 3 — Exam Box configuration layer tests."""

from __future__ import annotations

import json
from pathlib import Path

from gapi.cache import InMemoryCache
from gapi.exam_box import (
    DEFAULT_EXAM_BOX_DIR,
    ExamBoxConfig,
    ExamBoxConfigLoader,
    load_template,
    resolve_exam_box_config,
)
from gapi.llm import MockClient
from gapi.normalize import normalize
from gapi.pipeline import Pipeline, PipelineConfig
from gapi.schema import Question, RubricItem, Submission
from gapi.store import InMemorySubmissionStore, SqliteStore, apply_migrations


def _cal():
    return [{"answer": f"cal {i}", "item_ids": []} for i in range(25)]


def _make_q(exam_id="EX1", question_id="Q1", profile="text"):
    return Question(
        exam_id=exam_id,
        question_id=question_id,
        subject="general",
        lang="en",
        text="Explain the concept.",
        rubric_version="v1",
        items=[
            RubricItem(id="R1", text_ar="شرح", text_en="Explains", points=2.0),
        ],
        calibration=_cal(),
        profile=profile,
        tolerance=0.0,
    )


def test_templates_validate_against_model():
    for name in ("default_global.json", "essay_ar.json", "math_science.json"):
        data = load_template(DEFAULT_EXAM_BOX_DIR / name)
        cfg = ExamBoxConfig.model_validate(data)
        assert cfg.exam_id
        assert cfg.unify_taa_marbuta_in_hash is False
    schema_path = DEFAULT_EXAM_BOX_DIR / "exam_box.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["title"] == "ExamBoxConfig"


def test_resolution_precedence_and_source_map():
    resolved = resolve_exam_box_config(
        "EX-A",
        tenant_id="tenant-1",
        global_default={"batch_size": 25, "provider_primary": "together", "temperature": 0.1},
        tenant_default={"batch_size": 15, "max_rps": 10.0},
        exam_override={"batch_size": 6, "cache_scope": "global_exam"},
    )
    cfg = resolved.config
    assert cfg.batch_size == 6
    assert cfg.max_rps == 10.0
    assert cfg.provider_primary == "together"
    assert cfg.temperature == 0.1
    assert cfg.cache_scope == "global_exam"
    assert resolved.source_map["batch_size"] == "exam"
    assert resolved.source_map["cache_scope"] == "exam"
    assert resolved.source_map["max_rps"] == "tenant"
    assert resolved.source_map["provider_primary"] == "global"
    assert resolved.source_map["temperature"] == "global"
    assert resolved.source_map["allow_partial"] == "default"
    assert resolved.source_map["is_paused"] == "default"


def test_two_exam_boxes_isolated_in_same_process():
    q_a = _make_q(exam_id="EX-A", question_id="Q-SHARED")
    q_b = _make_q(exam_id="EX-B", question_id="Q-SHARED")

    box_a = ExamBoxConfig(
        exam_id="EX-A",
        tenant_id="tenant-a",
        provider_primary="together",
        batch_size=2,
        cache_scope="tenant_isolated",
        prefix_caching_enabled=False,
        calibration_limit=25,
    )
    box_b = ExamBoxConfig(
        exam_id="EX-B",
        tenant_id="tenant-b",
        provider_primary="openrouter",
        batch_size=5,
        cache_scope="global_exam",
        prefix_caching_enabled=True,
        calibration_limit=25,
    )

    seen_prompts_a: list[str] = []
    seen_prompts_b: list[str] = []

    def _make_recording_client(store_list):
        def _resp(prompt: str) -> str:
            store_list.append(prompt)
            import re
            idxs = re.findall(r"^(\d+)\|<ans_[a-z0-9_]+>", prompt, re.MULTILINE)
            return "\n".join(f"{i}|R1" for i in idxs)
        return MockClient(responder=_resp)

    cache = InMemoryCache()
    pipe_a = Pipeline(
        q_a,
        _make_recording_client(seen_prompts_a),
        model="m1",
        provider=box_a.provider_primary,
        cache=cache,
        config=PipelineConfig(batch_size=20, allow_small=True),
        exam_box=box_a,
    )
    pipe_b = Pipeline(
        q_b,
        _make_recording_client(seen_prompts_b),
        model="m2",
        provider=box_b.provider_primary,
        cache=cache,
        config=PipelineConfig(batch_size=20, allow_small=True),
        exam_box=box_b,
    )

    subs_a = [
        Submission(submission_id=f"a-{i}", student_id=f"s-{i}", question_id="Q-SHARED", answer=f"unique answer a {i}")
        for i in range(4)
    ]
    subs_b = [
        Submission(submission_id=f"b-{i}", student_id=f"s-{i}", question_id="Q-SHARED", answer=f"unique answer b {i}")
        for i in range(4)
    ]

    grades_a = pipe_a.grade(subs_a)
    grades_b = pipe_b.grade(subs_b)
    assert len(grades_a) == 4
    assert len(grades_b) == 4
    # batch_size=2 -> 2 LLM calls for 4 unique answers; batch_size=5 -> 1 LLM call
    assert len(seen_prompts_a) == 2
    assert len(seen_prompts_b) == 1
    # Uncached provider caps calibration examples at <= 8
    cal_lines_a = [ln for ln in seen_prompts_a[0].splitlines() if ln.startswith("<ans_") and " -> " in ln]
    cal_lines_b = [ln for ln in seen_prompts_b[0].splitlines() if ln.startswith("<ans_") and " -> " in ln]
    assert len(cal_lines_a) == 8
    # Cached provider keeps all 25 calibration examples
    assert len(cal_lines_b) == 25


def test_sqlite_persistence_and_hot_reload():
    store = SqliteStore(":memory:")
    apply_migrations(store.conn)
    loader = ExamBoxConfigLoader(store)

    # Initial save
    initial = ExamBoxConfig(exam_id="EX-HOT", tenant_id="t1", batch_size=10, temperature=0.0)
    store.upsert_exam_box(initial)
    first = loader.get("EX-HOT", tenant_id="t1")
    assert first.config.batch_size == 10
    assert first.source_map["batch_size"] == "exam"

    # Update DB row -> next loader.get() picks it up immediately without restart
    updated = initial.model_copy(update={"batch_size": 35, "temperature": 0.2})
    store.upsert_exam_box(updated)
    second = loader.get("EX-HOT", tenant_id="t1")
    assert second.config.batch_size == 35
    assert second.config.temperature == 0.2

    listed = store.list_exam_boxes(tenant_id="t1")
    assert len(listed) == 1
    assert listed[0].exam_id == "EX-HOT"


def test_unify_taa_marbuta_in_hash_only():
    q = _make_q(profile="text")
    grader_off, hash_off = normalize("مكتبة", q, unify_taa_marbuta_in_hash=False)
    grader_on, hash_on = normalize("مكتبة", q, unify_taa_marbuta_in_hash=True)
    # Grader form NEVER changes ة -> ه
    assert grader_off == "مكتبة"
    assert grader_on == "مكتبة"
    # Hash form changes ONLY when flag is explicitly True
    assert hash_off == "مكتبة"
    assert hash_on == "مكتبه"
