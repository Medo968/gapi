"""Question / rubric loading (T1).

Validation itself lives in schema.py so every construction path is checked, not
just the file loader. This module adds file I/O and error context.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import Question


class RubricError(ValueError):
    """A question file could not be read or failed contract validation."""


def question_from_dict(data: Any, *, source: str = "<dict>") -> Question:
    try:
        return Question.model_validate(data)
    except ValueError as exc:
        raise RubricError(f"{source}: {exc}") from exc


def load_question(path: str | Path) -> Question:
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise RubricError(f"{p}: cannot read question file: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RubricError(f"{p}: invalid JSON: {exc}") from exc
    return question_from_dict(data, source=str(p))


def load_questions(path) -> dict[str, Question]:
    """Load one question from a JSON file, or all *.json from a directory.

    Raises ValueError on a missing path, an empty directory, or a duplicate
    question_id.
    """
    p = Path(path)
    if not p.exists():
        raise ValueError(f"questions path does not exist: {p}")
    if p.is_file():
        paths = [p]
    elif p.is_dir():
        paths = sorted(p.glob("*.json"))
        if not paths:
            raise ValueError(f"no question files in directory: {p}")
    else:
        raise ValueError(f"questions path is neither a file nor a directory: {p}")

    out: dict[str, Question] = {}
    for qpath in paths:
        q = load_question(qpath)
        if q.question_id in out:
            raise ValueError(f"duplicate question_id {q.question_id!r}")
        out[q.question_id] = q
    return out
