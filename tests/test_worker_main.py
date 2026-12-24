"""Phase 2 task 14 - worker entry point (python -m gapi.worker).

Reads Settings, loads questions from a file or directory, builds a client
based on settings.provider, and runs loop against a SqliteStore with
migrations applied.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest

import gapi.worker as worker_mod
from gapi.config import Settings
from gapi.llm import LLMFatalError, MockClient, OllamaClient, OpenRouterClient
from gapi.schema import Submission
from gapi.store import SqliteStore, apply_migrations
from gapi.worker import build_client, load_questions
from gapi.worker import main as worker_main

pytestmark = pytest.mark.synthetic


def _sub(sid, qid="Q1"):
    return Submission(
        submission_id=sid, student_id="STU", question_id=qid, answer="a",
    )


def _qdir(tmp_path, make_question, *qids):
    qdir = tmp_path / "qs"
    qdir.mkdir(exist_ok=True)
    for qid in qids or ("Q1",):
        q = make_question("text", question_id=qid)
        (qdir / f"{qid}.json").write_text(q.model_dump_json(), encoding="utf-8")
    return qdir


@pytest.fixture
def no_logging(monkeypatch):
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: None)


# ---- build_client ----

def test_build_client_mock():
    s = Settings.from_env({"GAPI_PROVIDER": "mock"})
    assert isinstance(build_client(s), MockClient)


def test_build_client_ollama():
    s = Settings.from_env({"GAPI_PROVIDER": "ollama", "GAPI_MODEL": "test:latest"})
    c = build_client(s)
    assert isinstance(c, OllamaClient)
    assert c.model == "test:latest"


def test_build_client_openrouter():
    s = Settings.from_env({
        "GAPI_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": "sk-real",
        "GAPI_PROVIDER_ONLY": "sail-research",
    })
    c = build_client(s)
    assert isinstance(c, OpenRouterClient)
    assert c._body_fixed["provider"]["only"] == ["sail-research"]
    assert c._body_fixed["model"] == "deepseek/deepseek-v4.1-flash-1214"


# ---- load_questions ----

def test_load_questions_single_file(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    p = tmp_path / "Q1.json"
    p.write_text(q.model_dump_json(), encoding="utf-8")
    qs = load_questions(p)
    assert list(qs.keys()) == ["Q1"]


def test_load_questions_directory(tmp_path, make_question):
    qdir = _qdir(tmp_path, make_question, "Q1", "Q2")
    assert set(load_questions(qdir).keys()) == {"Q1", "Q2"}


def test_load_questions_missing_path(tmp_path):
    with pytest.raises(ValueError):
        load_questions(tmp_path / "nope")


def test_load_questions_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="no question"):
        load_questions(tmp_path)


def test_load_questions_duplicate_qid(tmp_path, make_question):
    q = make_question("text", question_id="Q1")
    (tmp_path / "a.json").write_text(q.model_dump_json(), encoding="utf-8")
    (tmp_path / "b.json").write_text(q.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(tmp_path)


# ---- main ----

def test_main_once_calls_loop_with_iterations_1(tmp_path, monkeypatch, no_logging, make_question):
    qdir = _qdir(tmp_path, make_question)
    captured = []
    monkeypatch.setattr(worker_mod, "loop", lambda *a, **kw: captured.append(kw))
    rc = worker_main(
        argv=["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "db"), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 0
    assert len(captured) == 1
    assert captured[0]["iterations"] == 1


def test_main_without_once_calls_loop_with_iterations_none(tmp_path, monkeypatch, no_logging, make_question):
    qdir = _qdir(tmp_path, make_question)
    captured = []
    monkeypatch.setattr(worker_mod, "loop", lambda *a, **kw: captured.append(kw))
    rc = worker_main(
        argv=["--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "db"), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 0
    assert captured[0]["iterations"] is None


def test_main_once_end_to_end(tmp_path, no_logging, make_question):
    qdir = _qdir(tmp_path, make_question, "Q1")
    db_path = tmp_path / "gapi.db"

    store = SqliteStore(str(db_path))
    apply_migrations(store.conn)
    store.enqueue(_sub("S1", qid="Q1"))
    store.close()

    rc = worker_main(
        argv=["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(db_path), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 0

    store2 = SqliteStore(str(db_path))
    try:
        assert store2.get_status("S1") == "auto"
        g = store2.get_grade("S1")
        assert g is not None
        assert g.model == "mock"
    finally:
        store2.close()


def test_main_handles_llm_fatal_error(tmp_path, monkeypatch, no_logging, make_question, capsys):
    qdir = _qdir(tmp_path, make_question)

    def raising_loop(*a, **kw):
        raise LLMFatalError("HTTP 401: bad key", status=401, attempts=1)

    monkeypatch.setattr(worker_mod, "loop", raising_loop)
    rc = worker_main(
        argv=["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "db"), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 3
    assert "FATAL" in capsys.readouterr().err


def test_main_handles_config_error(tmp_path, no_logging, make_question):
    qdir = _qdir(tmp_path, make_question)
    rc = worker_main(
        argv=["--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "db"), "GAPI_PROVIDER": "nope"},
    )
    assert rc == 2


def test_main_handles_bad_questions_path(tmp_path, no_logging):
    rc = worker_main(
        argv=["--once", "--questions", str(tmp_path / "nope")],
        env={"GAPI_STORE_PATH": str(tmp_path / "db"), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 2


def test_main_configures_logging(tmp_path, monkeypatch, make_question):
    qdir = _qdir(tmp_path, make_question)
    called = []
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: called.append(kw))
    monkeypatch.setattr(worker_mod, "loop", lambda *a, **kw: None)
    worker_main(
        argv=["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "db"), "GAPI_PROVIDER": "mock"},
    )
    assert len(called) == 1


# ---- build_client honours mock_mode ----
def test_build_client_mock_honours_mode():
    # MockClient(mode="full") awards items by reading rubric lines (- R<n> [...])
    # out of the prompt -- so the test prompt must include them.
    s = Settings.from_env({"GAPI_PROVIDER": "mock", "GAPI_MOCK_MODE": "full"})
    c = build_client(s)
    prompt = "- R1 [1] first item\n- R2 [0.5] second item\n1|<ans_0123abcd>x</ans_0123abcd>"
    reply = c.complete(prompt)
    assert "R1" in reply.text


def test_build_client_ollama_uses_base_url():
    s = Settings.from_env({
        "GAPI_PROVIDER": "ollama",
        "GAPI_MODEL": "nanbeige4.3-3b:latest",
        "GAPI_OLLAMA_URL": "http://192.168.100.14:11434",
    })
    c = build_client(s)
    assert c.base_url == "http://192.168.100.14:11434"
    assert c.model == "nanbeige4.3-3b:latest"
