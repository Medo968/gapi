"""Unit tests for the 5 production-wiring features:
1. API key encryption at rest + legacy plaintext passthrough.
2. Dashboard exam sync to store.save_question + deterministic MCQ/Bool grading in worker.
3. Worker loading & decrypting dashboard-saved API keys from system_state.
4. Auto-creating HMAC Tenant credentials when adding a teacher.
5. Student-level completion webhook (student_exam_completed) with deduplication.
"""

from __future__ import annotations

import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.config import Settings
from gapi.crypto import decrypt_secret, encrypt_secret
from gapi.llm import MockClient
from gapi.schema import Submission
from gapi.store import InMemorySubmissionStore
from gapi.teachers import maybe_enqueue_student_exam_webhook
from gapi.tenants import namespaced
from gapi.worker import run_once


def test_crypto_round_trip_and_legacy_plaintext():
    secret = "test-master-secret-123"
    raw = "sk-or-v1-supersecretvalue9876"
    enc = encrypt_secret(raw, secret=secret)
    assert enc.startswith("enc:v1:")
    assert raw not in enc
    assert decrypt_secret(enc, secret=secret) == raw
    # Legacy plaintext stored before encryption passes through cleanly
    assert decrypt_secret("legacy-plain-key", secret=secret) == "legacy-plain-key"
    assert decrypt_secret("", secret=secret) == ""


def test_admin_encrypts_api_keys_at_rest_and_masks_in_response(monkeypatch):
    monkeypatch.setenv("GAPI_SECRET_KEY", "unit-test-enc-key")
    store = InMemorySubmissionStore()
    app = create_app(store, admin_token="adm-tok")
    tc = TestClient(app)

    r = tc.put(
        "/admin/llm-settings",
        headers={"X-Admin-Token": "adm-tok"},
        json={
            "provider": "google_ai_studio",
            "model": "gemma-4-26b-a4b-it",
            "api_key": "sk-or-v1-abcdef123456",
            "google_api_key": "AIzaSyTestGoogleKey9999",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["has_api_key"] is True
    assert body["api_key_masked"] == "sk-or-...3456"
    assert body["has_google_api_key"] is True
    assert body["google_api_key_masked"] == "AIzaSy...9999"

    # Verify stored at rest in system_state is encrypted, not plaintext
    raw_or = store.get_system_state("openrouter_api_key")
    raw_gg = store.get_system_state("google_ai_studio_api_key")
    assert raw_or.startswith("enc:v1:")
    assert raw_gg.startswith("enc:v1:")
    assert "sk-or-v1-abcdef123456" not in raw_or
    assert "AIzaSyTestGoogleKey9999" not in raw_gg


def test_create_teacher_auto_creates_hmac_tenant():
    store = InMemorySubmissionStore()
    app = create_app(store, admin_token="adm-tok")
    tc = TestClient(app)

    r = tc.post(
        "/admin/teachers",
        headers={"X-Admin-Token": "adm-tok"},
        json={"name": "Dr. Sara", "teacher_id": "sara"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["token"].startswith("tch_")
    creds = data["tenant_credentials"]
    assert creds["tenant_id"] == "sara"
    assert creds["key_id"] == "key_sara"
    assert len(creds["secret"]) == 64

    tenant = store.get_tenant("sara")
    assert tenant is not None
    assert tenant.key_id == "key_sara"
    assert tenant.secret == creds["secret"]


def test_exam_sync_deterministic_objective_grading_and_completion_webhook():
    store = InMemorySubmissionStore()
    app = create_app(store, admin_token="adm-tok")
    tc = TestClient(app)

    # Create teacher + configure webhook
    tr = tc.post(
        "/admin/teachers",
        headers={"X-Admin-Token": "adm-tok"},
        json={"name": "Mr. Ali", "teacher_id": "ali"},
    )
    assert tr.status_code == 200
    store.set_tenant_webhook("ali", "https://teacher.example/webhook")

    # Create exam with 1 MCQ + 1 Bool
    er = tc.post(
        "/admin/exams",
        headers={"X-Admin-Token": "adm-tok"},
        json={
            "exam_id": "quiz1",
            "title": "Quiz 1",
            "teacher_id": "ali",
            "questions": [
                {
                    "type": "mcq",
                    "header": "Capital of Egypt?",
                    "options": [
                        {"id": "A", "text": "Cairo"},
                        {"id": "B", "text": "Alexandria"},
                    ],
                    "allow_multiple": False,
                    "max_choices": 1,
                    "correct_option_ids": ["A"],
                    "score": 2.0,
                },
                {
                    "type": "bool",
                    "header": "The Nile flows north.",
                    "correct_answer": True,
                    "score": 1.0,
                },
            ],
        },
    )
    assert er.status_code == 200
    synced = er.json()["synced_question_ids"]
    assert synced == ["quiz1_q1", "quiz1_q2"]

    questions = {q.question_id: q for q in store.list_questions(tenant_id="ali", exam_id="quiz1")}
    assert set(questions.keys()) == {"quiz1_q1", "quiz1_q2"}

    # Submit student st1 for both questions (Q1 correct, Q2 wrong)
    store.enqueue_checked(
        Submission(
            submission_id=namespaced("ali", "sub1"),
            student_id="st1",
            question_id="quiz1_q1",
            answer="A",
        ),
        tenant_id="ali",
        content_hash=None,
    )
    store.enqueue_checked(
        Submission(
            submission_id=namespaced("ali", "sub2"),
            student_id="st1",
            question_id="quiz1_q2",
            answer="false",
        ),
        tenant_id="ali",
        content_hash=None,
    )

    def _boom_client(_q):
        raise AssertionError("LLM client should NOT be called for objective MCQ/Bool questions")

    stats = run_once(
        store,
        questions,
        _boom_client,
        model="mock",
        provider="mock",
    )
    assert stats.graded == 2

    # Verify grades
    g1 = store.get_grade(namespaced("ali", "sub1"))
    g2 = store.get_grade(namespaced("ali", "sub2"))
    assert g1 is not None and g1.score == 2.0 and g1.provider == "deterministic" and g1.tier == 1
    assert g2 is not None and g2.score == 0.0 and g2.provider == "deterministic" and g2.tier == 1

    # Verify student_exam_completed webhook was enqueued once
    events = store.webhook_due("2099-01-01T00:00:00+00:00", limit=20)
    completed = [json.loads(e["payload"]) for e in events if json.loads(e["payload"]).get("event") == "student_exam_completed"]
    assert len(completed) == 1
    ev = completed[0]
    assert ev["student_id"] == "st1"
    assert ev["exam_id"] == "quiz1"
    assert ev["total_score"] == 2.0
    assert ev["max_score"] == 3.0
    assert ev["status"] == "complete"
    assert len(ev["answers"]) == 2

    # Calling again must not duplicate the webhook
    assert maybe_enqueue_student_exam_webhook(store, "ali", "quiz1", "st1") is False


def test_worker_decrypts_dashboard_saved_api_keys(monkeypatch):
    monkeypatch.setenv("GAPI_SECRET_KEY", "worker-test-secret")
    store = InMemorySubmissionStore()
    store.set_system_state("default_provider", "google_ai_studio")
    store.set_system_state("default_model", "gemma-4-26b-a4b-it")
    store.set_system_state("google_ai_studio_api_key", encrypt_secret("AIzaSyDecryptedWorkerKey"))

    app = create_app(store, admin_token="adm-tok")
    tc = TestClient(app)
    tc.post(
        "/admin/exams",
        headers={"X-Admin-Token": "adm-tok"},
        json={
            "exam_id": "essay1",
            "title": "Essay 1",
            "questions": [
                {
                    "type": "essay",
                    "header": "Explain gravity.",
                    "rubrics": [{"id": "R1", "question": "Mentions mass", "score": 2.0}],
                }
            ],
        },
    )
    questions = {q.question_id: q for q in store.list_questions(tenant_id="default", exam_id="essay1")}
    store.enqueue(Submission(
        submission_id=namespaced("default", "es1"),
        student_id="st1",
        question_id="essay1_q1",
        answer="Gravity pulls masses together.",
    ))

    captured = {}

    def _fake_build_client(settings, *, provider=None, model=None, gate=None):
        captured["provider"] = provider
        captured["model"] = model
        captured["google_key"] = settings.google_ai_studio_key
        return MockClient()

    base_settings = Settings.from_env({
        "GAPI_PROVIDER": "mock",
        "GAPI_MODEL": "mock",
        "GAPI_STORE_PATH": ":memory:",
        "GAPI_OLLAMA_URL": "mock://local",
    })

    with patch("gapi.worker.build_client", side_effect=_fake_build_client):
        run_once(
            store,
            questions,
            lambda _q: MockClient(),
            model="mock",
            provider="mock",
            settings=base_settings,
        )

    assert captured["provider"] == "google_ai_studio"
    assert captured["model"] == "gemma-4-26b-a4b-it"
    assert captured["google_key"] == "AIzaSyDecryptedWorkerKey"


def test_grade_accepted_answer_strips_trailing_parenthetical_note():
    from gapi.teachers import EssayQuestionSpec, EssayRubricSpec, grade_accepted_answer

    spec = EssayQuestionSpec(
        header="أدخل (إنّ) على الجملة.",
        rubrics=[EssayRubricSpec(id="R1", question="صحة الإعراب", score=2.0)],
        accepted_answers=["إنّ معلمينا وعلماءَنا المخلصين حريصون على نشر العلم."],
    )
    ans_with_note = (
        "إنّ معلمينا وعلماءَنا المخلصين حريصون على نشر العلم. "
        "(معلمينا: اسم إنّ منصوب بالياء، وعلماءَنا: معطوف منصوب بالفتحة، وحريصون: خبر إنّ مرفوع بالواو)"
    )
    grade = grade_accepted_answer(spec, submission_id="sub_q40", answer=ans_with_note)
    assert grade is not None
    assert grade.score == 2.0
    assert grade.max_score == 2.0
    assert grade.provider == "deterministic"
    assert grade.tier == 1


def test_worker_multi_worker_flag_skips_single_worker_lock():
    from gapi.worker import main as worker_main

    lock_called = False

    class _LockedStore(InMemorySubmissionStore):
        def try_acquire_worker_lock(self):
            nonlocal lock_called
            lock_called = True
            return False

    fake_store = _LockedStore()
    env = {
        "GAPI_PROVIDER": "mock",
        "GAPI_MODEL": "mock",
        "GAPI_STORE_PATH": ":memory:",
        "GAPI_OLLAMA_URL": "mock://local",
    }

    with patch("gapi.worker.open_store", return_value=fake_store), patch(
        "gapi.worker.loop", return_value=None
    ):
        rc_default = worker_main(["--questions-from-store", "--once"], env=env)
        assert rc_default == 6
        assert lock_called is True

        lock_called = False
        rc_multi = worker_main(
            ["--questions-from-store", "--once", "--multi-worker"], env=env
        )
        assert rc_multi == 0
        assert lock_called is False

        lock_called = False
        rc_env = worker_main(
            ["--questions-from-store", "--once"],
            env={**env, "GAPI_MULTI_WORKER": "1"},
        )
        assert rc_env == 0
        assert lock_called is False

