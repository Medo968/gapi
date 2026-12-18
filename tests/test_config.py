"""Phase 2 task 9 - env-driven settings.

A single Settings object that every entry point (api, worker, analytics) reads
from env, so nothing calls os.environ at random places.

Validation happens in from_env(): batch_size in 1..50, interval > 0, port in
1..65535, provider in {mock, ollama, openrouter}, and provider=openrouter
requires OPENROUTER_API_KEY.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest

from gapi.config import ConfigError, Settings

pytestmark = pytest.mark.synthetic


# ---- defaults ----

def test_settings_defaults():
    s = Settings.from_env({})
    assert s.store_path == "gapi.db"
    assert s.wal_root is None
    assert s.provider == "mock"
    assert s.model == "mock"
    assert s.openrouter_key is None
    assert s.batch_size == 20
    assert s.interval_s == 3600.0
    assert s.host == "127.0.0.1"
    assert s.port == 8000
    assert s.api_token is None
    assert s.require_auth is False


def test_settings_is_frozen():
    s = Settings.from_env({})
    with pytest.raises(Exception):  # FrozenInstanceError, but any Exception works
        s.port = 9999  # type: ignore[misc]


# ---- env overrides ----

def test_env_overrides():
    s = Settings.from_env({
        "GAPI_STORE_PATH": "/var/lib/gapi/gapi.db",
        "GAPI_WAL_ROOT": "/var/lib/gapi/wal",
        "GAPI_PROVIDER": "ollama",
        "GAPI_MODEL": "medo-fast:latest",
        "GAPI_BATCH_SIZE": "40",
        "GAPI_INTERVAL_S": "1800",
        "GAPI_HOST": "0.0.0.0",
        "GAPI_PORT": "9090",
        "GAPI_API_TOKEN": "secret-token",
        "GAPI_REQUIRE_AUTH": "true",
    })
    assert s.store_path == "/var/lib/gapi/gapi.db"
    assert s.wal_root == "/var/lib/gapi/wal"
    assert s.provider == "ollama"
    assert s.model == "medo-fast:latest"
    assert s.batch_size == 40
    assert s.interval_s == 1800.0
    assert s.host == "0.0.0.0"
    assert s.port == 9090
    assert s.api_token == "secret-token"
    assert s.require_auth is True


def test_empty_string_for_wal_root_is_treated_as_none():
    s = Settings.from_env({"GAPI_WAL_ROOT": ""})
    assert s.wal_root is None


# ---- provider-aware defaults ----

def test_provider_ollama_uses_default_ollama_model():
    s = Settings.from_env({"GAPI_PROVIDER": "ollama"})
    assert s.model == "medo-fast:latest"


def test_provider_openrouter_uses_default_openrouter_model():
    s = Settings.from_env({
        "GAPI_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": "sk-real-key",
    })
    assert s.model == "deepseek/deepseek-v4.1-flash-1214"
    assert s.openrouter_key == "sk-real-key"


# ---- validation ----

def test_provider_validation():
    with pytest.raises(ConfigError, match="provider"):
        Settings.from_env({"GAPI_PROVIDER": "nope"})


def test_batch_size_too_small_rejected():
    with pytest.raises(ConfigError, match="batch_size"):
        Settings.from_env({"GAPI_BATCH_SIZE": "5"})


def test_batch_size_too_big_rejected():
    with pytest.raises(ConfigError, match="batch_size"):
        Settings.from_env({"GAPI_BATCH_SIZE": "51"})


def test_interval_zero_rejected():
    with pytest.raises(ConfigError, match="interval"):
        Settings.from_env({"GAPI_INTERVAL_S": "0"})


def test_port_out_of_range_rejected():
    with pytest.raises(ConfigError, match="port"):
        Settings.from_env({"GAPI_PORT": "70000"})


def test_openrouter_requires_key():
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        Settings.from_env({"GAPI_PROVIDER": "openrouter"})


def test_openrouter_placeholder_key_rejected():
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        Settings.from_env({
            "GAPI_PROVIDER": "openrouter",
            "OPENROUTER_API_KEY": "sk-or-...",
        })


def test_require_auth_without_token_rejected():
    with pytest.raises(ConfigError, match="api_token"):
        Settings.from_env({"GAPI_REQUIRE_AUTH": "true"})


# ---- boundary pin: exact 20 lower bound (matches PipelineConfig) ----
def test_batch_size_boundary_19_rejected():
    with pytest.raises(ConfigError, match="batch_size"):
        Settings.from_env({"GAPI_BATCH_SIZE": "19"})

def test_batch_size_boundary_20_accepted():
    s = Settings.from_env({"GAPI_BATCH_SIZE": "20"})
    assert s.batch_size == 20


# ---- provider_only (added for worker's build_client) ----
def test_provider_only_default():
    s = Settings.from_env({})
    assert s.provider_only == "modelrun"


def test_provider_only_from_env():
    s = Settings.from_env({"GAPI_PROVIDER_ONLY": "sail-research"})
    assert s.provider_only == "sail-research"


# ---- mock_mode (added for P2-19, decision #6) ----
def test_mock_mode_default():
    s = Settings.from_env({})
    assert s.mock_mode == "dash"


def test_mock_mode_full_allowed():
    s = Settings.from_env({"GAPI_MOCK_MODE": "full"})
    assert s.mock_mode == "full"


def test_mock_mode_rejects_unknown():
    with pytest.raises(ConfigError, match="mock_mode"):
        Settings.from_env({"GAPI_MOCK_MODE": "generous"})


def test_mock_mode_full_blocked_with_require_auth():
    with pytest.raises(ConfigError, match="mock_mode"):
        Settings.from_env({
            "GAPI_MOCK_MODE": "full",
            "GAPI_REQUIRE_AUTH": "true",
            "GAPI_API_TOKEN": "secret",
        })


def test_ollama_url_default():
    s = Settings.from_env({})
    assert s.ollama_url == "http://127.0.0.1:11434"


def test_ollama_url_from_env():
    s = Settings.from_env({"GAPI_OLLAMA_URL": "http://192.168.100.14:11434"})
    assert s.ollama_url == "http://192.168.100.14:11434"
