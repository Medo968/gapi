"""H4 chunk 4 - tenant admin CLI. Secrets printed once, never by tenant-list.
SYNTHETIC (rule 9).
"""
from __future__ import annotations

import re

import pytest

from gapi.admin import main
from gapi.store import open_store

pytestmark = pytest.mark.synthetic


def _run(tmp_path, argv):
    return main(argv, env={"GAPI_STORE_PATH": str(tmp_path / "admin.db")})


def _secret(out):
    return re.search(r"secret: ([0-9a-f]{64})", out).group(1)


def test_create_prints_key_and_secret_once(tmp_path, capsys):
    assert _run(tmp_path, ["tenant-create", "--id", "acme", "--name", "Acme"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"key_id: gk_[0-9a-f]{16}", out)
    assert re.search(r"secret: [0-9a-f]{64}", out)


def test_list_never_prints_secret(tmp_path, capsys):
    _run(tmp_path, ["tenant-create", "--id", "acme", "--name", "Acme"])
    secret = _secret(capsys.readouterr().out)
    assert _run(tmp_path, ["tenant-list"]) == 0
    out = capsys.readouterr().out
    assert "acme" in out
    assert secret not in out
    assert "secret" not in out.lower()


def test_rotate_prints_new_secret_and_invalidates_old(tmp_path, capsys):
    _run(tmp_path, ["tenant-create", "--id", "acme", "--name", "Acme"])
    old = _secret(capsys.readouterr().out)
    assert _run(tmp_path, ["tenant-rotate", "--id", "acme"]) == 0
    new = _secret(capsys.readouterr().out)
    assert new != old
    s = open_store(str(tmp_path / "admin.db"))
    try:
        assert s.get_tenant("acme").secret == new
    finally:
        s.close()


def test_pause_and_resume(tmp_path, capsys):
    _run(tmp_path, ["tenant-create", "--id", "acme", "--name", "Acme"])
    capsys.readouterr()
    assert _run(tmp_path, ["tenant-pause", "--id", "acme"]) == 0
    s = open_store(str(tmp_path / "admin.db"))
    assert s.get_tenant("acme").paused is True
    s.close()
    assert _run(tmp_path, ["tenant-resume", "--id", "acme"]) == 0
    s = open_store(str(tmp_path / "admin.db"))
    assert s.get_tenant("acme").paused is False
    s.close()


def test_create_invalid_id_rejected(tmp_path):
    assert _run(tmp_path, ["tenant-create", "--id", "Bad ID", "--name", "x"]) == 2


def test_rotate_unknown_tenant(tmp_path):
    assert _run(tmp_path, ["tenant-rotate", "--id", "ghost"]) == 2


def test_duplicate_create_rejected(tmp_path, capsys):
    assert _run(tmp_path, ["tenant-create", "--id", "acme", "--name", "Acme"]) == 0
    capsys.readouterr()
    assert _run(tmp_path, ["tenant-create", "--id", "acme", "--name", "Acme"]) == 2