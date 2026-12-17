"""Phase 2 task 13 - API entry point (python -m gapi.api).

build_app(settings) wires store + WAL + auth + metrics into a FastAPI app.
main(argv, env) reads Settings, builds the app, starts uvicorn.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gapi.api import __main__ as api_main
from gapi.config import Settings

pytestmark = pytest.mark.synthetic


def _settings(tmp_path, **env_overrides):
    env = {"GAPI_STORE_PATH": str(tmp_path / "gapi.db")}
    env.update(env_overrides)
    return Settings.from_env(env)


def _payload(sid):
    return {
        "submission_id": sid,
        "student_id": "STU",
        "question_id": "Q1",
        "answer": "a",
    }


@pytest.fixture
def no_logging(monkeypatch):
    monkeypatch.setattr(api_main, "configure_logging", lambda **kw: None)


# ---- build_app ----

def test_build_app_returns_fastapi(tmp_path):
    settings = _settings(tmp_path)
    app = api_main.build_app(settings)
    try:
        assert isinstance(app, FastAPI)
        assert app.state.store is not None
        assert app.state.settings is settings
    finally:
        app.state.store.close()


def test_build_app_creates_sqlite_file(tmp_path):
    settings = _settings(tmp_path)
    app = api_main.build_app(settings)
    try:
        assert (tmp_path / "gapi.db").exists()
    finally:
        app.state.store.close()


def test_build_app_applies_migrations(tmp_path):
    settings = _settings(tmp_path)
    app = api_main.build_app(settings)
    try:
        row = app.state.store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='submissions'"
        ).fetchone()
        assert row is not None
    finally:
        app.state.store.close()


def test_build_app_accepts_post(tmp_path):
    settings = _settings(tmp_path)
    app = api_main.build_app(settings)
    try:
        client = TestClient(app)
        r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
        assert r.status_code == 202
        assert app.state.store.get_status("S1") == "pending"
    finally:
        app.state.store.close()


def test_build_app_writes_wal_when_configured(tmp_path):
    wal_root = tmp_path / "wal"
    settings = _settings(tmp_path, GAPI_WAL_ROOT=str(wal_root))
    app = api_main.build_app(settings)
    try:
        client = TestClient(app)
        client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
        files = list(wal_root.glob("wal-*.jsonl"))
        assert len(files) == 1, f"expected a WAL file, got {files}"
    finally:
        app.state.store.close()


def test_build_app_requires_auth_when_require_auth_true(tmp_path):
    settings = _settings(
        tmp_path,
        GAPI_REQUIRE_AUTH="true",
        GAPI_API_TOKEN="secret",
    )
    app = api_main.build_app(settings)
    try:
        client = TestClient(app)
        r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
        assert r.status_code == 401
        r = client.post(
            "/v1/submissions",
            json={"submissions": [_payload("S1")]},
            headers={"Authorization": "Bearer secret"},
        )
        assert r.status_code == 202
    finally:
        app.state.store.close()


def test_build_app_ignores_token_when_require_auth_false(tmp_path):
    settings = _settings(tmp_path, GAPI_API_TOKEN="secret")
    assert settings.require_auth is False
    assert settings.api_token == "secret"
    app = api_main.build_app(settings)
    try:
        client = TestClient(app)
        r = client.post("/v1/submissions", json={"submissions": [_payload("S1")]})
        assert r.status_code == 202, "token must be ignored when require_auth is false"
    finally:
        app.state.store.close()


# ---- main() ----

def test_main_calls_uvicorn_run(tmp_path, monkeypatch, no_logging):
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    rc = api_main.main(
        argv=[],
        env={"GAPI_STORE_PATH": str(tmp_path / "gapi.db")},
    )
    assert rc == 0
    assert len(calls) == 1
    _app, kw = calls[0]
    assert kw["host"] == "127.0.0.1"
    assert kw["port"] == 8000


def test_main_uses_settings_host_and_port(tmp_path, monkeypatch, no_logging):
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    api_main.main(
        argv=[],
        env={
            "GAPI_STORE_PATH": str(tmp_path / "gapi.db"),
            "GAPI_HOST": "0.0.0.0",
            "GAPI_PORT": "9000",
        },
    )
    assert calls[0]["host"] == "0.0.0.0"
    assert calls[0]["port"] == 9000


def test_main_returns_2_on_config_error(tmp_path, no_logging):
    rc = api_main.main(
        argv=[],
        env={
            "GAPI_STORE_PATH": str(tmp_path / "gapi.db"),
            "GAPI_PROVIDER": "nope",
        },
    )
    assert rc == 2


def test_main_returns_2_when_openrouter_key_missing(tmp_path, no_logging):
    rc = api_main.main(
        argv=[],
        env={
            "GAPI_STORE_PATH": str(tmp_path / "gapi.db"),
            "GAPI_PROVIDER": "openrouter",
        },
    )
    assert rc == 2


def test_main_configures_logging(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(api_main, "configure_logging", lambda level: called.append(level))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    api_main.main(
        argv=[],
        env={"GAPI_STORE_PATH": str(tmp_path / "gapi.db")},
    )
    assert len(called) == 1
