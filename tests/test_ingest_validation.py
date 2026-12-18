"""H1 - per-item ingest validation (answer cap, known questions, batch limit).

SYNTHETIC plumbing tests only (rule 9). No model calls, no real student data.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from gapi.api import create_app
from gapi.config import ConfigError, Settings
from gapi.store import InMemorySubmissionStore
from gapi import wal as _wal

pytestmark = pytest.mark.synthetic


def _payload(sid, qid="Q1", answer="a", student="STU"):
    return {"submission_id": sid, "student_id": student,
            "question_id": qid, "answer": answer}


def _wal_ids(root):
    ids = []
    for p in _wal.list_pending_wal_files(root):
        ids.extend(s.submission_id for s in _wal.read_wal_file(p))
    return ids


@pytest.fixture
def store():
    return InMemorySubmissionStore()


def test_answer_8001_chars_rejected(store, tmp_path):
    root = tmp_path / "wal"
    client = TestClient(create_app(store, wal_root=root))
    r = client.post("/v1/submissions", json={"submissions": [
        _payload("BIG", answer="x" * 8001)]})
    assert r.status_code == 202
    body = r.json()
    assert body["accepted"] == []
    assert body["rejected"] == [{"submission_id": "BIG", "reason": "answer_too_long"}]
    assert store.get_status("BIG") is None
    assert "BIG" not in _wal_ids(root)


def test_answer_8000_chars_accepted(store, tmp_path):
    root = tmp_path / "wal"
    client = TestClient(create_app(store, wal_root=root))
    r = client.post("/v1/submissions", json={"submissions": [
        _payload("OK", answer="x" * 8000)]})
    assert r.status_code == 202
    assert r.json()["accepted"] == ["OK"]
    assert r.json()["rejected"] == []
    assert store.get_status("OK") == "pending"
    assert "OK" in _wal_ids(root)


def test_valid_sibling_accepted_when_one_rejected(store, tmp_path):
    root = tmp_path / "wal"
    client = TestClient(create_app(store, wal_root=root))
    r = client.post("/v1/submissions", json={"submissions": [
        _payload("BIG", answer="x" * 8001), _payload("GOOD", answer="short")]})
    assert r.status_code == 202
    body = r.json()
    assert body["accepted"] == ["GOOD"]
    assert body["rejected"] == [{"submission_id": "BIG", "reason": "answer_too_long"}]
    assert store.get_status("GOOD") == "pending"
    assert store.get_status("BIG") is None
    assert _wal_ids(root) == ["GOOD"]


def test_empty_answer_is_valid(store):
    client = TestClient(create_app(store))
    r = client.post("/v1/submissions", json={"submissions": [_payload("EMPTY", answer="")]})
    assert r.status_code == 202
    assert r.json()["accepted"] == ["EMPTY"]
    assert store.get_status("EMPTY") == "pending"


def test_custom_max_answer_chars(store):
    client = TestClient(create_app(store, max_answer_chars=10))
    r = client.post("/v1/submissions", json={"submissions": [
        _payload("OVER", answer="x" * 11), _payload("AT", answer="x" * 10)]})
    assert r.status_code == 202
    body = r.json()
    assert body["accepted"] == ["AT"]
    assert body["rejected"] == [{"submission_id": "OVER", "reason": "answer_too_long"}]


def test_rejected_key_always_present(store):
    client = TestClient(create_app(store))
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
    assert r.status_code == 202
    assert r.json()["rejected"] == []


def test_unknown_question_rejected_when_known_set(store, tmp_path):
    root = tmp_path / "wal"
    client = TestClient(create_app(store, wal_root=root, known_question_ids={"Q1"}))
    r = client.post("/v1/submissions", json={"submissions": [
        _payload("KNOWN", qid="Q1"), _payload("UNKNOWN", qid="Q_NOPE")]})
    assert r.status_code == 202
    body = r.json()
    assert body["accepted"] == ["KNOWN"]
    assert body["rejected"] == [{"submission_id": "UNKNOWN", "reason": "unknown_question"}]
    assert store.get_status("UNKNOWN") is None
    assert "UNKNOWN" not in _wal_ids(root)


def test_unknown_question_allowed_when_known_not_set(store):
    client = TestClient(create_app(store))
    r = client.post("/v1/submissions", json={"submissions": [_payload("ANY", qid="Q_WHATEVER")]})
    assert r.status_code == 202
    assert r.json()["accepted"] == ["ANY"]
    assert r.json()["rejected"] == []


def test_batch_above_max_items_is_422(store, monkeypatch):
    monkeypatch.setenv("GAPI_MAX_BATCH_ITEMS", "2")
    client = TestClient(create_app(store))
    r = client.post("/v1/submissions", json={"submissions": [
        _payload("S1"), _payload("S2"), _payload("S3")]})
    assert r.status_code == 422


def test_batch_at_max_items_accepted(store, monkeypatch):
    monkeypatch.setenv("GAPI_MAX_BATCH_ITEMS", "2")
    client = TestClient(create_app(store))
    r = client.post("/v1/submissions", json={"submissions": [_payload("S1"), _payload("S2")]})
    assert r.status_code == 202
    assert set(r.json()["accepted"]) == {"S1", "S2"}


def test_max_answer_chars_default():
    assert Settings.from_env({}).max_answer_chars == 8000


@pytest.mark.parametrize("val", ["1", "100000"])
def test_max_answer_chars_valid_boundaries(val):
    assert Settings.from_env({"GAPI_MAX_ANSWER_CHARS": val}).max_answer_chars == int(val)


@pytest.mark.parametrize("val", ["0", "100001", "abc"])
def test_max_answer_chars_invalid(val):
    with pytest.raises(ConfigError, match="(?i)max_answer_chars"):
        Settings.from_env({"GAPI_MAX_ANSWER_CHARS": val})


def test_max_batch_items_default():
    assert Settings.from_env({}).max_batch_items == 1000


@pytest.mark.parametrize("val", ["1", "10000"])
def test_max_batch_items_valid_boundaries(val):
    assert Settings.from_env({"GAPI_MAX_BATCH_ITEMS": val}).max_batch_items == int(val)


@pytest.mark.parametrize("val", ["0", "10001", "abc"])
def test_max_batch_items_invalid(val):
    with pytest.raises(ConfigError, match="(?i)max_batch_items"):
        Settings.from_env({"GAPI_MAX_BATCH_ITEMS": val})


def test_questions_unset_is_none():
    assert Settings.from_env({}).questions is None


def test_questions_path_set(tmp_path):
    p = tmp_path / "q.json"
    p.write_text("{}", encoding="utf-8")
    assert Settings.from_env({"GAPI_QUESTIONS": str(p)}).questions == str(p)


def test_questions_missing_path_rejected(tmp_path):
    with pytest.raises(ConfigError, match="questions"):
        Settings.from_env({"GAPI_QUESTIONS": str(tmp_path / "nope")})


def test_load_questions_in_rubric(tmp_path, question_dict):
    from gapi.rubric import load_questions
    p = tmp_path / "Q1.json"
    p.write_text(json.dumps(question_dict(question_id="Q1")), encoding="utf-8")
    assert set(load_questions(p)) == {"Q1"}


def test_load_questions_reexported_from_worker():
    import gapi.rubric as rubric
    import gapi.worker as worker
    assert worker.load_questions is rubric.load_questions


def test_build_app_rejects_unknown_question(tmp_path, question_dict):
    from gapi.api.__main__ import build_app
    qdir = tmp_path / "questions"
    qdir.mkdir()
    (qdir / "Q1.json").write_text(json.dumps(question_dict(question_id="Q1")), encoding="utf-8")
    settings = Settings.from_env({
        "GAPI_STORE_PATH": str(tmp_path / "gapi.db"),
        "GAPI_QUESTIONS": str(qdir)})
    app = build_app(settings)
    try:
        client = TestClient(app)
        r = client.post("/v1/submissions", json={"submissions": [
            _payload("KNOWN", qid="Q1"), _payload("UNKNOWN", qid="Q2")]})
        assert r.status_code == 202
        body = r.json()
        assert body["accepted"] == ["KNOWN"]
        assert body["rejected"] == [{"submission_id": "UNKNOWN", "reason": "unknown_question"}]
    finally:
        app.state.store.close()


def test_api_does_not_import_worker_or_pipeline():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "gapi" / "api" / "__init__.py").read_text("utf-8")
    for bad in ("from ..worker", "from ..pipeline", "import worker", "import pipeline"):
        assert bad not in src
