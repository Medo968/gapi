"""F1 - run_eval.py must actually run as a subprocess.

SYNTHETIC plumbing only (rule 9): --mock uses MockClient. No network, no spend.
The gold rows below are synthetic and are never accuracy evidence.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.synthetic

ROOT = Path(__file__).resolve().parents[1]
RUN_EVAL = ROOT / "evals" / "run_eval.py"
QUESTION = ROOT / "samples" / "question_ar.json"


def _run(*args, timeout=180):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env.pop("OPENROUTER_API_KEY", None)
    return subprocess.run(
        [sys.executable, str(RUN_EVAL), *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _detail(result):
    return (
        f"exit={result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )


def test_plumbing_mock_exits_zero():
    result = _run("--plumbing", "--mock")
    assert result.returncode == 0, _detail(result)


def test_gold_mock_reaches_gate_line(tmp_path):
    from gapi.rubric import load_question

    question = load_question(str(QUESTION))
    item_id = question.items[0].id

    rows = [
        {
            "question_id": question.question_id,
            "answer": f"synthetic answer {i}",
            "teacher_item_ids": [item_id],
            "split": "dev",
        }
        for i in range(1, 4)
    ]
    gold = tmp_path / "synthetic_gold.jsonl"
    gold.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    result = _run("--gold", str(gold), "--mock", "--question", str(QUESTION))
    assert result.returncode == 0, _detail(result)
    gate = [ln for ln in result.stdout.splitlines() if ln.startswith("GATE within-tolerance")]
    assert gate, "gate line not reached\n" + _detail(result)
