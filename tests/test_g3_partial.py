"""G3 - stale partial file guard.

If <out>.partial exists at start, exit 2 with a message, before any model call.
--overwrite-partial deletes it first. No resume logic.

SYNTHETIC only (rule 9): no network, no spend.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gapi import cli
from gapi.llm import LLMReply, parse_usage

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]
QUESTION = ROOT / "samples" / "question_ar.json"


def _write_answers(path, n=3):
    rows = [
        json.dumps({"submission_id": f"S{i}", "student_id": f"STU-{i}",
                    "answer": f"answer {i}"})
        for i in range(1, n + 1)
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


class _CountingClient:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return LLMReply(text="1|R1", model="m", provider="p",
                        usage=parse_usage({}))


def _stale_partial(out: Path) -> Path:
    partial = Path(str(out) + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text('{"submission_id": "OLD"}\n', encoding="utf-8")
    return partial


def test_stale_partial_exits_2_and_never_calls_client(tmp_path, monkeypatch):
    answers = tmp_path / "answers.jsonl"
    _write_answers(answers)
    out = tmp_path / "out" / "grades.jsonl"
    partial = _stale_partial(out)

    counting = _CountingClient()
    monkeypatch.setattr(cli, "make_client", lambda args: (counting, "m", "p"))

    rc = cli.main([
        "grade",
        "--question", str(QUESTION),
        "--answers", str(answers),
        "--out", str(out),
        "--provider", "mock",
    ])
    assert rc == 2, f"expected exit 2, got {rc}"
    assert counting.calls == 0, "no model call may happen when a stale partial exists"
    assert partial.exists(), "stale partial must be left untouched"
    assert '{"submission_id": "OLD"}' in partial.read_text(encoding="utf-8")


def test_stale_partial_message_mentions_overwrite_partial(tmp_path, monkeypatch, capsys):
    answers = tmp_path / "answers.jsonl"
    _write_answers(answers)
    out = tmp_path / "out" / "grades.jsonl"
    _stale_partial(out)

    counting = _CountingClient()
    monkeypatch.setattr(cli, "make_client", lambda args: (counting, "m", "p"))

    rc = cli.main([
        "grade", "--question", str(QUESTION), "--answers", str(answers),
        "--out", str(out), "--provider", "mock",
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--overwrite-partial" in err, f"error message must suggest the fix: {err!r}"


def test_overwrite_partial_replaces_stale_file(tmp_path, monkeypatch):
    answers = tmp_path / "answers.jsonl"
    _write_answers(answers)
    out = tmp_path / "out" / "grades.jsonl"
    partial = _stale_partial(out)

    counting = _CountingClient()
    monkeypatch.setattr(cli, "make_client", lambda args: (counting, "m", "p"))

    rc = cli.main([
        "grade", "--question", str(QUESTION), "--answers", str(answers),
        "--out", str(out), "--provider", "mock", "--overwrite-partial",
    ])
    assert rc == 0, f"expected 0, got {rc}"
    assert counting.calls >= 1
    assert not partial.exists(), "partial must be deleted on clean exit"
    assert out.exists()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    for line in lines:
        assert '"OLD"' not in line, "stale content must not survive"


def test_no_stale_partial_unaffected(tmp_path, monkeypatch):
    answers = tmp_path / "answers.jsonl"
    _write_answers(answers)
    out = tmp_path / "out" / "grades.jsonl"
    partial = Path(str(out) + ".partial")
    assert not partial.exists()

    counting = _CountingClient()
    monkeypatch.setattr(cli, "make_client", lambda args: (counting, "m", "p"))

    rc = cli.main([
        "grade", "--question", str(QUESTION), "--answers", str(answers),
        "--out", str(out), "--provider", "mock",
    ])
    assert rc == 0
    assert not partial.exists()
    assert out.exists()
