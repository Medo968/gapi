"""Tests for per-exam model selection and admin dual-grade shadow comparison."""

from __future__ import annotations

from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.llm import MockClient
from gapi.schema import Grade, Submission
from gapi.store import InMemorySubmissionStore, SqliteStore
from gapi.tenants import namespaced


def _essay_payload(exam_id: str = "ex1", **extra):
    return {
        "exam_id": exam_id,
        "title": "Arabic Test",
        "questions": [
            {
                "type": "mcq",
                "header": "Q1 MCQ",
                "options": [{"id": "A", "text": "Yes"}, {"id": "B", "text": "No"}],
                "correct_option_ids": ["A"],
                "score": 1.0,
            },
            {
                "type": "essay",
                "header": "Explain metaphor.",
                "rubrics": [{"id": "R1", "question": "Defines metaphor clearly", "score": 2.0}],
            },
        ],
        **extra,
    }


def test_admin_can_set_and_update_per_exam_model_but_teacher_cannot():
    store = InMemorySubmissionStore()
    app = create_app(store, admin_token="adm-tok")
    tc = TestClient(app)

    # Admin creates exam with explicit provider & model
    r = tc.post(
        "/admin/exams",
        headers={"X-Admin-Token": "adm-tok"},
        json=_essay_payload("ex_custom", provider="wafer", model="deepseek/deepseek-v4.1-flash-1214"),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "wafer"
    assert body["model"] == "deepseek/deepseek-v4.1-flash-1214"

    eb = store.get_exam_box("default", "ex_custom")
    assert eb is not None
    assert eb.provider_primary == "wafer"
    assert eb.model_slug == "deepseek/deepseek-v4.1-flash-1214"

    # Admin updates exam model
    r2 = tc.put(
        "/admin/exams/default/ex_custom/model",
        headers={"X-Admin-Token": "adm-tok"},
        json={"provider": "google_ai_studio", "model": "gemma-4-26b-a4b-it"},
    )
    assert r2.status_code == 200
    assert r2.json()["provider"] == "google_ai_studio"
    assert r2.json()["model"] == "gemma-4-26b-a4b-it"
    eb2 = store.get_exam_box("default", "ex_custom")
    assert eb2.provider_primary == "google_ai_studio"
    assert eb2.model_slug == "gemma-4-26b-a4b-it"

    # Teacher creates exam attempting to override provider/model -> ignored
    tr = tc.post(
        "/admin/teachers",
        headers={"X-Admin-Token": "adm-tok"},
        json={"name": "Ms. Nadia", "teacher_id": "nadia"},
    )
    tok = tr.json()["token"]
    r3 = tc.post(
        "/admin/exams",
        headers={"X-Teacher-Token": tok},
        json=_essay_payload("ex_tch", provider="evil", model="expensive-model"),
    )
    assert r3.status_code == 200
    assert r3.json()["provider"] is None
    assert r3.json()["model"] is None


def test_shadow_compare_does_not_overwrite_main_grades_and_reports_deltas():
    store = InMemorySubmissionStore()
    app = create_app(store, admin_token="adm-tok")
    tc = TestClient(app)

    tc.post(
        "/admin/exams",
        headers={"X-Admin-Token": "adm-tok"},
        json=_essay_payload("ex_ab", provider="wafer", model="deepseek/deepseek-v4.1-flash-1214"),
    )

    qid_mcq = "ex_ab_q1"
    qid_essay = "ex_ab_q2"
    sub_mcq = namespaced("default", "s1_q1")
    sub_e1 = namespaced("default", "s1_q2")
    sub_e2 = namespaced("default", "s2_q2")

    store.enqueue(Submission(submission_id=sub_mcq, student_id="s1", question_id=qid_mcq, answer="A"))
    store.enqueue(Submission(submission_id=sub_e1, student_id="s1", question_id=qid_essay, answer="A clear metaphor."))
    store.enqueue(Submission(submission_id=sub_e2, student_id="s2", question_id=qid_essay, answer="Short answer."))

    store.save_grade(Grade(
        submission_id=sub_mcq, item_ids=["R1"], score=1.0, max_score=1.0,
        reason="MCQ exact", tier=1, status="auto", flags=[], model="mcq-rule-v1",
        provider="deterministic", prompt_version="mcq-v1", rubric_version="v1",
    ))
    store.save_grade(Grade(
        submission_id=sub_e1, item_ids=["R1"], score=0.0, max_score=2.0,
        reason="Main said 0", tier=1, status="auto", flags=[],
        model="deepseek/deepseek-v4.1-flash-1214", provider="wafer",
        prompt_version="p1", rubric_version="v1",
    ))
    store.save_grade(Grade(
        submission_id=sub_e2, item_ids=["R1"], score=2.0, max_score=2.0,
        reason="Main said 2", tier=1, status="auto", flags=[],
        model="deepseek/deepseek-v4.1-flash-1214", provider="wafer",
        prompt_version="p1", rubric_version="v1",
    ))

    # Run shadow compare with mock test model (MockClient awards full marks = 2.0 on R1)
    r = tc.post(
        "/admin/exams/default/ex_ab/shadow-compare",
        headers={"X-Admin-Token": "adm-tok"},
        json={"test_provider": "mock", "test_model": "mock-test-v1", "limit_per_question": 50},
    )
    assert r.status_code == 200
    report = r.json()
    assert report["total_compared"] == 2
    assert report["skipped_objective_questions"] == 1
    assert report["test_provider"] == "mock"
    assert report["test_model"] == "mock-test-v1"
    assert report["exact_matches"] + report["disagreement_count"] == 2
    assert report["test_usage"]["total_tokens"] >= 0

    # Real student grades MUST remain untouched
    assert store.get_grade(sub_e1).score == 0.0
    assert store.get_grade(sub_e1).model == "deepseek/deepseek-v4.1-flash-1214"
    assert store.get_grade(sub_e2).score == 2.0

    # GET returns the stored report
    r_get = tc.get("/admin/exams/default/ex_ab/shadow-compare", headers={"X-Admin-Token": "adm-tok"})
    assert r_get.status_code == 200
    assert r_get.json()["test_model"] == "mock-test-v1"


def test_sqlite_list_graded_submissions(tmp_path):
    from gapi.store import open_store

    store = open_store(str(tmp_path / "test.db"))
    try:
        sub = Submission(submission_id="default::s1", student_id="s1", question_id="q1", answer="Hello")
        store.enqueue_checked(sub, tenant_id="default", content_hash=None)
        store.save_grade(Grade(
            submission_id="default::s1", item_ids=["R1"], score=1.5, max_score=2.0,
            reason="ok", tier=1, status="auto", flags=[],
            model="m1", provider="p1", prompt_version="pv1", rubric_version="rv1",
        ))
        pairs = store.list_graded_submissions("default", "q1", limit=10)
        assert len(pairs) == 1
        got_sub, got_grade = pairs[0]
        assert got_sub.submission_id == "default::s1"
        assert got_sub.answer == "Hello"
        assert got_grade.score == 1.5
    finally:
        store.close()


def test_deepseek_direct_client_and_encrypted_admin_key(monkeypatch):
    from gapi.config import Settings
    from gapi.llm import DeepSeekDirectClient, build_client

    monkeypatch.setenv("GAPI_SECRET_KEY", "ds-test-secret")
    settings = Settings.from_env({
        "GAPI_PROVIDER": "deepseek_direct",
        "GAPI_MODEL": "deepseek-flash",
        "DEEPSEEK_API_KEY": "sk-ds-env-1234567890",
        "GAPI_STORE_PATH": ":memory:",
        "GAPI_OLLAMA_URL": "mock://local",
    })
    cli = build_client(settings)
    assert isinstance(cli, DeepSeekDirectClient)
    assert cli.model == "deepseek-flash"
    assert cli._payload("hi")["thinking"] == {"type": "disabled"}

    store = InMemorySubmissionStore()
    app = create_app(store, admin_token="adm-tok")
    tc = TestClient(app)
    r = tc.put(
        "/admin/llm-settings",
        headers={"X-Admin-Token": "adm-tok"},
        json={
            "provider": "deepseek_direct",
            "model": "deepseek-flash",
            "deepseek_api_key": "sk-ds-saved-987654",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["has_deepseek_api_key"] is True
    assert body["deepseek_api_key_masked"] == "sk-ds-...7654"
    raw_ds = store.get_system_state("deepseek_api_key")
    assert raw_ds.startswith("enc:v1:")
    assert "sk-ds-saved-987654" not in raw_ds
