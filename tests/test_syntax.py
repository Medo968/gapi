"""F1 - every Python file in the repo must parse.

The suite stayed green while evals/run_eval.py raised IndentationError, because
no test imported that file. This sweep closes that hole.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("gapi", "evals", "tests")


def _python_files():
    for name in PACKAGES:
        base = ROOT / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path


def test_every_python_file_compiles():
    files = list(_python_files())
    assert files, "no Python files found - the sweep is misconfigured"
    failures = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        try:
            compile(path.read_text(encoding="utf-8"), rel, "exec")
        except SyntaxError as exc:
            failures.append(f"{rel}:{exc.lineno}: {exc.msg}")
    assert not failures, "files that do not parse:\n" + "\n".join(failures)
