from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.mcp_server import handle_rpc
from gapi.store import InMemorySubmissionStore


def _make_client(store):
    app = create_app(store, tenant_auth=False, admin_token="admin-secret")
    return TestClient(app)


def test_teacher_crud_and_rbac():
    store = InMemorySubmissionStore()
    client = _make_client(store)
    admin_hdr = {"X-Admin-Token": "admin-secret"}

    # Admin creates two teachers
    r1 = client.post("/admin/teachers", headers=admin_hdr, json={"name": "Dr. Ahmed", "teacher_id": "ahmed"})
    assert r1.status_code == 200
    t1_token = r1.json()["token"]
    assert r1.json()["teacher"]["teacher_id"] == "ahmed"

    r2 = client.post("/admin/teachers", headers=admin_hdr, json={"name": "Ms. Sara", "teacher_id": "sara"})
    assert r2.status_code == 200
    t2_token = r2.json()["token"]

    t1_hdr = {"X-Teacher-Token": t1_token}
    t2_hdr = {"X-Teacher-Token": t2_token}

    # Teacher identity check
    me = client.get("/admin/auth/me", headers=t1_hdr)
    assert me.status_code == 200
    assert me.json()["role"] == "teacher"
    assert me.json()["teacher_id"] == "ahmed"

    # Teacher CANNOT change provider/model, pause, manage teachers, or view all token stats
    assert client.get("/admin/llm-settings", headers=t1_hdr).status_code == 401
    assert client.put("/admin/llm-settings", headers=t1_hdr, json={"provider": "mock", "model": "mock"}).status_code == 401
    assert client.post("/admin/teachers", headers=t1_hdr, json={"name": "Evil"}).status_code == 401
    assert client.post("/admin/pause", headers=t1_hdr, json={"scope": "global", "paused": True}).status_code == 401
    assert client.get("/admin/token-stats", headers=t1_hdr).status_code == 401

    # Teacher 1 creates an exam with MCQ (multi-select), Bool, and Essay
    exam_payload = {
        "exam_id": "PHYS-1",
        "title": "Physics Quiz",
        "questions": [
            {
                "type": "mcq",
                "header": "Which are vector quantities?",
                "options": [
                    {"id": "A", "text": "Velocity"},
                    {"id": "B", "text": "Mass"},
                    {"id": "C", "text": "Force"},
                    {"id": "D", "text": "Speed"},
                ],
                "allow_multiple": True,
                "max_choices": 2,
                "correct_option_ids": ["A", "C"],
                "score": 2,
            },
            {
                "type": "bool",
                "header": "Earth orbits the Sun.",
                "correct_answer": True,
                "score": 1,
            },
            {
                "type": "essay",
                "header": "Explain Newton's second law.",
                "rubrics": [
                    {"id": "R1", "question": "Did the student state F = ma?", "score": 1},
                    {"id": "R2", "question": "Did the student mention units (Newtons)?", "score": 1},
                    {"id": "R3", "question": "Did the student define acceleration?", "score": 1},
                ],
            },
        ],
    }
    created = client.post("/admin/exams", headers=t1_hdr, json=exam_payload)
    assert created.status_code == 200
    body = created.json()
    assert body["teacher_id"] == "ahmed"
    assert body["tenant_id"] == "ahmed"
    assert body["counts"] == {"mcq": 1, "bool": 1, "essay": 1}
    assert body["total_score"] == 6.0

    # Teacher 2 cannot see or delete Teacher 1's exam
    assert client.get("/admin/exams", headers=t2_hdr).json()["exams"] == []
    assert client.delete("/admin/exams/ahmed/PHYS-1", headers=t2_hdr).status_code == 403

    # Admin can create an exam FOR Teacher 2 (sara)
    admin_exam = client.post(
        "/admin/exams",
        headers=admin_hdr,
        json={
            "exam_id": "BIO-1",
            "title": "Biology Quiz",
            "teacher_id": "sara",
            "questions": [
                {"type": "bool", "header": "Mitochondria produce ATP.", "correct_answer": True, "score": 2}
            ],
        },
    )
    assert admin_exam.status_code == 200
    assert admin_exam.json()["teacher_id"] == "sara"
    assert admin_exam.json()["tenant_id"] == "sara"

    # Admin sees both exams; Sara sees only BIO-1
    assert len(client.get("/admin/exams", headers=admin_hdr).json()["exams"]) == 2
    sara_exams = client.get("/admin/exams", headers=t2_hdr).json()["exams"]
    assert [e["exam_id"] for e in sara_exams] == ["BIO-1"]

    # Rotate token invalidates old token
    rot = client.post("/admin/teachers/ahmed/rotate-token", headers=admin_hdr)
    assert rot.status_code == 200
    assert client.get("/admin/auth/me", headers=t1_hdr).status_code == 401
    assert client.get("/admin/auth/me", headers={"X-Teacher-Token": rot.json()["token"]}).status_code == 200

    # Delete teacher
    assert client.delete("/admin/teachers/ahmed", headers=admin_hdr).status_code == 200


def test_parse_rubric_message_endpoint():
    store = InMemorySubmissionStore()
    client = _make_client(store)
    admin_hdr = {"X-Admin-Token": "admin-secret"}

    raw = """Q1: What is the capital of France?
A) Berlin
B) Paris
C) Rome
D) Madrid
Correct: B

Q2: Water boils at 100C at sea level.
Correct: True

Q3: Explain photosynthesis ?
if answer includes sunlight : 1
// chlorophyll : 0.5
// glucose : 1
"""
    r = client.post("/admin/exams/parse-rubric", headers=admin_hdr, json={"raw_text": raw})
    assert r.status_code == 200
    qs = r.json()["questions"]
    assert len(qs) == 3
    assert qs[0]["type"] == "mcq"
    assert qs[0]["correct_option_ids"] == ["B"]
    assert qs[1]["type"] == "bool"
    assert qs[1]["correct_answer"] is True
    assert qs[2]["type"] == "essay"
    assert len(qs[2]["rubrics"]) == 3
    assert qs[2]["rubrics"][0]["score"] == 1.0
    assert qs[2]["rubrics"][1]["score"] == 0.5
    assert "chlorophyll" in qs[2]["rubrics"][1]["question"]


def test_mcp_server_initialize_and_tools_list():
    init = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "gapisp-control"

    tools_resp = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert "get_token_stats" in names
    assert "set_llm_provider_model" in names
    assert "create_teacher" in names
    assert "create_exam" in names
    assert "parse_rubric_to_exam" in names
