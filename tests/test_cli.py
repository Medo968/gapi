"""T10 — CLI. Written before verification. SYNTHETIC plumbing data only (rule 6)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from gapi.cli import CliError, main, make_client, read_answers, write_grades
from gapi.llm import LLMReply, TokenUsage, UsageRecorder

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "question_ar.json"


def _write_answers(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(path)


def _row(i):
    return {"submission_id": f"S{i}", "student_id": f"STU{i}", "answer": f"answer {i}"}


# ------------------------------------------------------------- read_answers --
def test_read_answers_preserves_order_and_stamps_question(tmp_path):
    p = _write_answers(tmp_path / "a.jsonl", [_row(1), _row(2)])
    subs = read_answers(p, "QX")
    assert [s.submission_id for s in subs] == ["S1", "S2"]
    assert all(s.question_id == "QX" for s in subs)
    assert subs[0].student_id == "STU1"


@pytest.mark.parametrize("drop", ["submission_id", "student_id", "answer"])
def test_read_answers_requires_each_field(tmp_path, drop):
    row = _row(1)
    row.pop(drop)
    p = _write_answers(tmp_path / "a.jsonl", [row])
    with pytest.raises(CliError, match=drop):
        read_answers(p, "QX")


def test_read_answers_rejects_invalid_json(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(CliError, match="invalid JSON"):
        read_answers(str(p), "QX")


def test_read_answers_rejects_duplicate_submission_id(tmp_path):
    p = _write_answers(tmp_path / "a.jsonl", [_row(1), _row(1)])
    with pytest.raises(CliError, match="duplicate submission_id"):
        read_answers(p, "QX")


def test_read_answers_rejects_non_string_answer(tmp_path):
    row = _row(1)
    row["answer"] = 42
    p = _write_answers(tmp_path / "a.jsonl", [row])
    with pytest.raises(CliError, match="answer must be a string"):
        read_answers(p, "QX")


def test_read_answers_rejects_empty_file(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(CliError, match="no answers"):
        read_answers(p, "QX")


def test_read_answers_reports_missing_file(tmp_path):
    with pytest.raises(CliError, match="cannot read answers file"):
        read_answers(str(tmp_path / "nope.jsonl"), "QX")


# -------------------------------------------------------------- write_grades --
def test_write_grades_round_trip_and_creates_parent_dirs(tmp_path, make_grade):
    out = tmp_path / "deep" / "nested" / "grades.jsonl"
    write_grades([make_grade(submission_id="S1"), make_grade(submission_id="S2")], str(out))
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert [json.loads(l)["submission_id"] for l in lines] == ["S1", "S2"]


def test_grade_output_does_not_leak_student_id(tmp_path, make_grade):
    out = tmp_path / "g.jsonl"
    write_grades([make_grade()], str(out))
    assert "student_id" not in json.loads(out.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- make_client --
def test_make_client_mock():
    _, model, provider = make_client(argparse.Namespace(provider="mock", mock_mode="dash"))
    assert (model, provider) == ("mock", "mock")


def test_make_client_ollama():
    _, model, provider = make_client(
        argparse.Namespace(provider="ollama", model="medo-fast:latest", num_ctx=8192))
    assert (model, provider) == ("medo-fast:latest", "ollama")


def test_make_client_openrouter_requires_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(CliError, match="OPENROUTER_API_KEY"):
        make_client(argparse.Namespace(provider="openrouter", model="x"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-...")
    with pytest.raises(CliError, match="placeholder"):
        make_client(argparse.Namespace(provider="openrouter", model="x"))


def test_make_client_rejects_unknown_provider():
    with pytest.raises(CliError, match="unknown provider"):
        make_client(argparse.Namespace(provider="nope"))


# --------------------------------------------------------------- usage recorder --
def test_usage_recorder_sums_tokens():
    class Inner:
        def complete(self, prompt):
            return LLMReply(text="1|-", model="m", provider="p",
                            usage=TokenUsage(prompt_tokens=10, completion_tokens=3,
                                             reasoning_tokens=0, cached_prompt_tokens=2,
                                             total_tokens=13))

    rec = UsageRecorder(Inner())
    rec.complete("a")
    rec.complete("b")
    assert rec.calls == 2
    assert rec.prompt_tokens == 20
    assert rec.completion_tokens == 6
    assert rec.cached_tokens == 4


# ------------------------------------------------------------------ end to end --
def test_main_end_to_end_mock(tmp_path, capsys):
    answers = _write_answers(tmp_path / "a.jsonl", [_row(i) for i in range(1, 26)])
    out = str(tmp_path / "sub" / "grades.jsonl")
    code = main(["grade", "--question", str(SAMPLE), "--answers", answers,
                 "--out", out, "--provider", "mock", "--mock-mode", "full"])
    assert code == 0
    captured = capsys.readouterr()
    assert "wrote" in captured.out
    assert "plumbing evidence only" in captured.err
    lines = Path(out).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 25
    grades = [json.loads(l) for l in lines]
    assert [g["submission_id"] for g in grades] == [f"S{i}" for i in range(1, 26)]
    assert all(g["status"] == "auto" for g in grades)
    assert all("student_id" not in g for g in grades)


def test_main_returns_2_on_bad_answers(tmp_path):
    p = _write_answers(tmp_path / "a.jsonl", [_row(1), _row(1)])
    out = str(tmp_path / "g.jsonl")
    code = main(["grade", "--question", str(SAMPLE), "--answers", p,
                 "--out", out, "--provider", "mock"])
    assert code == 2
    assert not Path(out).exists()


def test_make_client_ollama_honours_env_url(monkeypatch):
    monkeypatch.setenv("GAPI_OLLAMA_URL", "http://192.168.100.14:11434")
    client, model, provider = make_client(argparse.Namespace(
        provider="ollama", model="nanbeige4.3-3b:latest", num_ctx=8192))
    assert provider == "ollama"
    assert client.base_url == "http://192.168.100.14:11434"
