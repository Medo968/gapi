"""T0 — repo skeleton (tests written first, executor rule 2).

Asserts the section 3 layout exists and that the rule 5 dependency fence holds.
"""

from __future__ import annotations

import importlib
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

MODULES = [
    "schema", "normalize", "hashing", "cache", "rubric",
    "prompts", "llm", "parser", "scoring", "router", "pipeline",
]

# Phase 1 (rule 5): pydantic, httpx. Phase 2-2 adds the FastAPI ingest layer,
# so fastapi + uvicorn are now allowed runtime dependencies too. The fence
# stays: any further runtime dep still fails this test.
ALLOWED_RUNTIME = {"pydantic", "httpx", "fastapi", "uvicorn", "psycopg"}
ALLOWED_DEV = {"pytest"}


def _dep_name(spec: str) -> str:
    return re.split(r"[^A-Za-z0-9._-]", spec.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))


def test_python_version():
    assert sys.version_info >= (3, 11)


def test_package_imports():
    gapi = importlib.import_module("gapi")
    assert isinstance(gapi.__version__, str) and gapi.__version__


@pytest.mark.parametrize("name", MODULES)
def test_contract_module_imports(name):
    assert importlib.import_module(f"gapi.{name}") is not None


@pytest.mark.parametrize(
    "rel",
    ["pyproject.toml", ".env.example", ".gitignore", "evals/run_eval.py", "evals/gold", "tests"],
)
def test_layout_exists(rel):
    assert (ROOT / rel).exists(), rel


def test_runtime_dependencies_are_fenced():
    declared = {_dep_name(d) for d in _pyproject()["project"]["dependencies"]}
    assert declared <= ALLOWED_RUNTIME, declared - ALLOWED_RUNTIME


def test_dev_dependencies_are_fenced():
    declared = {_dep_name(d) for d in _pyproject()["project"]["optional-dependencies"]["dev"]}
    assert declared <= ALLOWED_DEV, declared - ALLOWED_DEV


def test_env_example_ships_no_key():
    for line in (ROOT / ".env.example").read_text("utf-8").splitlines():
        line = line.strip()
        if line.startswith("OPENROUTER_API_KEY"):
            assert line.split("=", 1)[1].strip() == "", "never ship a real key"


def test_gitignore_protects_secrets_and_gold():
    lines = {l.strip() for l in (ROOT / ".gitignore").read_text("utf-8").splitlines()}
    assert ".env" in lines
    assert "!.env.example" in lines
    assert "evals/gold/*" in lines
