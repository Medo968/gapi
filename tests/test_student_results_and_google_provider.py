import json
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.llm import DEFAULT_GOOGLE_AI_STUDIO_URL, GoogleAIStudioClient, build_client
from gapi.schema import CalibrationAnswer, Grade, Question, RubricItem, Submission
from gapi.store import InMemorySubmissionStore


def _cal():
    return [CalibrationAnswer(answer=f"cal {i}", item_ids=[]) for i in range(25)]


def test_student_by_student_exam_results():
    store = InMemorySubmissionStore()
    q1 = Question(
        exam_id="EX1", question_id="Q1", subject="physics", lang="en",
        text="State Newton's second law.", rubric_version="v1",
        items=[RubricItem(id="R1", text_ar="نقطة 1", text_en="F = ma", points=2.0)],
        calibration=_cal(), profile="text", tolerance=0.0,
    )
    q2 = Question(
        exam_id="EX1", question_id="Q2", subject="physics", lang="en",
        text="Define velocity.", rubric_version="v1",
        items=[RubricItem(id="R1", text_ar="نقطة 1", text_en="Rate of change of position", points=3.0)],
        calibration=_cal(), profile="text", tolerance=0.0,
    )
    store.save_question("default", q1)
    store.save_question("default", q2)

    for sid, student_id, qid, score, max_score, status in [
        ("s1", "st-1", "Q1", 2.0, 2.0, "auto"),
        ("s2", "st-1", "Q2", 3.0, 3.0, "auto"),
        ("s3", "st-2", "Q1", 1.0, 2.0, "review"),
    ]:
        store.enqueue_checked(
            Submission(submission_id=sid, student_id=student_id, question_id=qid, answer="ans"),
            tenant_id="default", content_hash=f"h-{sid}",
        )
        store.save_grade(Grade(
            submission_id=sid, item_ids=["R1"], score=score, max_score=max_score,
            reason="ok", tier=2, status=status, flags=[],
            model="mock", provider="mock", prompt_version="p2", rubric_version="v1",
        ))

    client = TestClient(create_app(store, tenant_auth=False, admin_token="adm"))
    r = client.get("/v1/exams/EX1/results")
    assert r.status_code == 200
    body = r.json()
    assert body["exam_id"] == "EX1"
    assert body["question_count"] == 2
    assert body["student_count"] == 2

    st1, st2 = body["students"]
    assert st1["student_id"] == "st-1"
    assert st1["total_score"] == 5.0
    assert st1["max_score"] == 5.0
    assert st1["percent"] == 100.0
    assert st1["status"] == "complete"
    assert len(st1["answers"]) == 2

    assert st2["student_id"] == "st-2"
    assert st2["total_score"] == 1.0
    assert st2["pending_count"] == 1
    assert st2["review_count"] == 1
    assert st2["status"] == "review"

    single = client.get("/v1/exams/EX1/students/st-1/grades")
    assert single.status_code == 200
    assert single.json()["total_score"] == 5.0
    assert len(single.json()["answers"]) == 2

    missing = client.get("/v1/exams/EX1/students/nobody/grades")
    assert missing.status_code == 404


def test_google_ai_studio_client_and_build_client():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "gemma-4-26b-a4b-it",
                "choices": [{"message": {"content": "0|R1"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            },
        )

    cli = GoogleAIStudioClient(
        api_key="AIzaTestKey123456",
        model="gemma-4-26b-a4b-it",
        transport=httpx.MockTransport(handler),
    )
    reply = cli.complete("grade this")
    assert reply.provider == "google_ai_studio"
    assert reply.model == "gemma-4-26b-a4b-it"
    assert captured["url"] == DEFAULT_GOOGLE_AI_STUDIO_URL
    assert captured["auth"] == "Bearer AIzaTestKey123456"
    assert "provider" not in captured["body"]
    assert "reasoning" not in captured["body"]

    settings = SimpleNamespace(
        provider="google_ai_studio",
        model="gemma-4-31b-it",
        mock_mode="dash",
        ollama_url="mock://local",
        openrouter_key=None,
        google_ai_studio_key="AIzaTestKey999",
        provider_only="together",
    )
    built = build_client(settings, provider="gemini", model="gemma-4-31b-it")
    assert isinstance(built, GoogleAIStudioClient)
    assert built.model == "gemma-4-31b-it"


def test_admin_llm_settings_stores_masked_google_key():
    store = InMemorySubmissionStore()
    client = TestClient(create_app(store, tenant_auth=False, admin_token="adm"))
    hdr = {"X-Admin-Token": "adm"}

    r = client.put(
        "/admin/llm-settings",
        headers=hdr,
        json={
            "provider": "google_ai_studio",
            "model": "gemma-4-26b-a4b-it",
            "parser_provider": "google_ai_studio",
            "parser_model": "gemma-4-31b-it",
            "google_api_key": "AIzaSySecretKey987654321",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["has_google_api_key"] is True
    assert "SecretKey" not in (body["google_api_key_masked"] or "")


def test_google_ai_studio_strips_thought_tags():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gemma-4-26b-a4b-it",
                "choices": [{
                    "message": {
                        "content": "<thought>Let me check rubric R1.\nYes, covered.</thought>\n0|R1",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 45},
            },
        )

    cli = GoogleAIStudioClient(
        api_key="AIzaTestKey123456",
        model="gemma-4-26b-a4b-it",
        transport=httpx.MockTransport(handler),
    )
    reply = cli.complete("grade this")
    assert reply.text == "0|R1"
    assert "<thought>" not in reply.text
    assert "Let me check rubric R1." in reply.thinking
