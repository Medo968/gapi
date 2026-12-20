"""Repo hygiene guard (Fix Pass 6 C2, the old R4).

A scratch script (_fix.py) that regex-rewrote gapi/store.py once broke the
store and was left tracked at the repo root. This guard fails if any tracked
file at the repo root is named `_*.py`, so such scratch scripts can never be
committed again. Skipped when git is unavailable (e.g. a source tarball).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_tracked_underscore_scripts_at_repo_root():
    if shutil.which("git") is None:
        pytest.skip("git unavailable")
    try:
        proc = subprocess.run(
            ["git", "ls-files"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git unavailable")
    if proc.returncode != 0:
        pytest.skip("not a git checkout")
    offenders = [
        line
        for line in proc.stdout.splitlines()
        if "/" not in line and line.startswith("_") and line.endswith(".py")
    ]
    assert offenders == [], (
        f"scratch scripts tracked at repo root: {offenders}; "
        "put one-off helpers under the system temp dir, not in the repo"
    )