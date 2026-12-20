"""J2 - GAPI_RUN_TOKEN_CAP is wired: worker.main builds one Budget for the
whole process run and every Pipeline shares it. SYNTHETIC."""
from __future__ import annotations

import pytest

import gapi.worker as worker_mod
from gapi.llm import MockClient
from gapi.schema import Submission
from gapi.store import SqliteStore, apply_migrations

pytestmark = pytest.mark.synthetic


def _setup(tmp_path, make_question, n=100):
    q = make_question("text", question_id="Q1")
    qfile = tmp_path / "Q1.json"
    qfile.write_text(q.model_dump_json(), encoding="utf-8")
    db = tmp_path / "gapi.db"
    store = SqliteStore(str(db))
    apply_migrations(store.conn)
    for i in range(n):
        store.enqueue(Submission(
            submission_id=f"S{i:03d}", student_id="STU",
            question_id="Q1", answer=f"synthetic answer {i}",
        ))
    store.close()
    return qfile, db


def _statuses(db):
    s = SqliteStore(str(db))
    try:
        return [s.get_status(f"S{i:03d}") for i in range(100)]
    finally:
        s.close()


def test_run_token_cap_exits_5_and_second_run_finishes(tmp_path, make_question, monkeypatch):
    qfile, db = _setup(tmp_path, make_question)
    monkeypatch.setattr(worker_mod, "configure_logging", lambda **kw: None)
    monkeypatch.setattr(worker_mod, "build_client",
                        lambda _s, gate=None: MockClient(tokens_per_call=100))
    env = {
        "GAPI_STORE_PATH": str(db),
        "GAPI_PROVIDER": "mock",
        "GAPI_RUN_TOKEN_CAP": "150",
        "GAPI_LLM_CONCURRENCY": "1",
    }
    rc = worker_mod.main(["--questions", str(qfile), "--once"], env=env)
    assert rc == 5
    st = _statuses(db)
    assert st.count("auto") == 40
    assert st.count("pending") == 60
    env2 = dict(env, GAPI_RUN_TOKEN_CAP="0")
    rc2 = worker_mod.main(["--questions", str(qfile), "--once"], env=env2)
    assert rc2 == 0
    assert _statuses(db).count("auto") == 100