"""R3: missing K1 coverage plus the concurrent processing-error test."""
from __future__ import annotations

import logging
import pytest

from gapi import worker as worker_mod
from gapi.llm import MockClient
from gapi.schema import Submission
from gapi.store import open_store


def _sub(sid, qid, answer="answer"):
    return Submission(submission_id=sid, student_id="STU", question_id=qid, answer=answer)


@pytest.mark.parametrize("case", ["missing", "unreadable", "empty"])
def test_worker_main_injection_errors_return_2(tmp_path, make_question, monkeypatch, case):
    from gapi import router as router_mod

    q = make_question("text", question_id="Q1")
    qdir = tmp_path / "questions"
    qdir.mkdir()
    (qdir / "Q1.json").write_text(q.model_dump_json(), encoding="utf-8")

    if case == "missing":
        def raiser(path=None):
            raise FileNotFoundError("no injection file")
    elif case == "unreadable":
        def raiser(path=None):
            raise PermissionError("denied")
    else:
        def raiser(path=None):
            return ()

    monkeypatch.setattr(router_mod, "load_injection_words", raiser)
    rc = worker_mod.main(
        ["--once", "--questions", str(qdir)],
        env={"GAPI_STORE_PATH": str(tmp_path / "db"), "GAPI_PROVIDER": "mock"},
    )
    assert rc == 2


def test_pass_mark_routes_to_review_via_worker(tmp_path, make_question):
    q = make_question("text", question_id="Q1", pass_mark=0.0, pass_mark_distance=100.0)
    store = open_store(str(tmp_path / "s.db"))
    store.enqueue(_sub("S1", "Q1"))
    worker_mod.run_once(store, {"Q1": q}, lambda _q: MockClient(mode="full"),
                        model="mock", provider="mock")
    g = store.get_grade("S1")
    assert g.status == "review"
    assert "near_pass_mark" in g.flags


def test_length_max_routes_to_review_via_worker(tmp_path, make_question):
    q = make_question("text", question_id="Q1", length_max=2)
    store = open_store(str(tmp_path / "s.db"))
    store.enqueue(_sub("S1", "Q1", answer="this answer is long"))
    worker_mod.run_once(store, {"Q1": q}, lambda _q: MockClient(mode="full"),
                        model="mock", provider="mock")
    g = store.get_grade("S1")
    assert g.status == "review"
    assert "unusual_length" in g.flags


def test_concurrent_processing_error_is_logged_and_raised(tmp_path, make_question, monkeypatch):
    import gapi.pipeline as pipeline_mod

    q = make_question("text", question_id="Q1")
    store = open_store(str(tmp_path / "s.db"))
    for i in range(100):
        store.enqueue(_sub(f"S{i:03d}", "Q1", answer=f"answer {i}"))

    def boom(*args, **kwargs):
        raise RuntimeError("parse boom zz")

    seen = []

    class _Rec:
        def exception(self, fmt, *args):
            seen.append(fmt % args if args else fmt)
        def __getattr__(self, name):
            return lambda *a, **k: None

    monkeypatch.setattr("gapi.pipeline.parse_reply", boom)
    monkeypatch.setattr(pipeline_mod, "logger", _Rec())
    with pytest.raises(RuntimeError):
        worker_mod.run_once(store, {"Q1": q}, lambda _q: MockClient(mode="full"),
                            model="mock", provider="mock",
                            batch_size=20, concurrency=4)
    assert any("parse boom zz" in msg for msg in seen), seen
