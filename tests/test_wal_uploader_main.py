"""Phase 2 task 21 - WAL uploader entry point (python -m gapi.wal_uploader).

Reads Settings, opens FileStorage(settings.storage_root), and runs upload_loop
with wal_root. --once runs one pass (cron/systemd-timer friendly); default
loops forever. Missing settings -> exit 2.

SYNTHETIC only (rule 9).
"""

from __future__ import annotations

import pytest

from gapi.schema import Submission
from gapi.storage import FileStorage
from gapi.wal import append_submission, list_pending_wal_files
from gapi.wal_uploader import main as uploader_main

pytestmark = pytest.mark.synthetic


@pytest.fixture(autouse=True)
def _no_logging(monkeypatch):
    """Don't let configure_logging() wipe pytest's root logger handlers."""
    monkeypatch.setattr(
        "gapi.wal_uploader.configure_logging", lambda **kw: None
    )


def _sub(sid, qid="Q1"):
    return Submission(
        submission_id=sid, student_id="STU", question_id=qid, answer="a",
    )


def _env(tmp_path, **over):
    wal = tmp_path / "wal"
    stor = tmp_path / "storage"
    wal.mkdir(exist_ok=True)
    stor.mkdir(exist_ok=True)
    env = {
        "GAPI_WAL_ROOT": str(wal),
        "GAPI_STORAGE_ROOT": str(stor),
        "GAPI_PROVIDER": "mock",
    }
    env.update(over)
    return env, wal, stor


# ---- config errors ----

def test_missing_wal_root_exits_2(tmp_path):
    env, _wal, _stor = _env(tmp_path)
    env.pop("GAPI_WAL_ROOT")
    rc = uploader_main(["--once"], env=env)
    assert rc == 2


def test_missing_storage_root_exits_2(tmp_path):
    env, _wal, _stor = _env(tmp_path)
    env.pop("GAPI_STORAGE_ROOT")
    rc = uploader_main(["--once"], env=env)
    assert rc == 2


def test_provider_config_error_exits_2(tmp_path):
    env, _wal, _stor = _env(tmp_path, GAPI_PROVIDER="nope")
    rc = uploader_main(["--once"], env=env)
    assert rc == 2


# ---- --once behaviour ----

def test_once_uploads_closed_hour_files(tmp_path):
    env, wal, stor = _env(tmp_path)
    # write a file for a closed hour + one for the current hour
    append_submission(wal, _sub("S1"), hour_bucket="2020010100")
    append_submission(wal, _sub("S2"), hour_bucket="2999123123")

    rc = uploader_main(["--once"], env=env)
    assert rc == 0

    backend = FileStorage(stor)
    assert backend.exists("wal-2020010100.jsonl")
    # current-hour file was NOT uploaded
    assert not backend.exists("wal-2999123123.jsonl")
    assert (wal / "wal-2999123123.jsonl").exists()
    # closed-hour file was renamed to .uploaded
    assert (wal / "wal-2020010100.jsonl.uploaded").exists()


def test_once_empty_wal_dir_is_success(tmp_path):
    env, wal, _stor = _env(tmp_path)
    rc = uploader_main(["--once"], env=env)
    assert rc == 0


def test_once_uploads_do_not_leave_pending_files(tmp_path):
    env, wal, _stor = _env(tmp_path)
    append_submission(wal, _sub("S1"), hour_bucket="2020010100")
    append_submission(wal, _sub("S2"), hour_bucket="2020010101")

    rc = uploader_main(["--once"], env=env)
    assert rc == 0
    # both closed-hour files uploaded; no wal-*.jsonl left except current-hour
    pending = list_pending_wal_files(wal)
    assert all("2020010100" not in p.name and "2020010101" not in p.name
               for p in pending)


def test_once_second_run_is_noop(tmp_path):
    env, wal, _stor = _env(tmp_path)
    append_submission(wal, _sub("S1"), hour_bucket="2020010100")

    rc1 = uploader_main(["--once"], env=env)
    rc2 = uploader_main(["--once"], env=env)
    assert rc1 == 0
    assert rc2 == 0
    # still exactly one uploaded file
    uploaded = list((tmp_path / "storage").glob("wal-*"))
    assert len(uploaded) == 1


# ---- loop default (iterations=1 passed directly for test) ----

def test_loop_iterations_1_does_not_sleep(tmp_path, monkeypatch, capsys):
    env, wal, stor = _env(tmp_path)
    append_submission(wal, _sub("S1"), hour_bucket="2020010100")

    # monkeypatch time.sleep to fail loudly if the loop tries to sleep
    import time as _time
    def fake_sleep(secs):
        raise AssertionError(f"loop must not sleep when --once / iterations=1")
    # the CLI path uses upload_loop's default sleep = time.sleep. Replace
    # wal_uploader's sleep so --once can't hit it.
    monkeypatch.setattr("gapi.wal_uploader.time.sleep", fake_sleep, raising=False) \
        if hasattr(__import__("gapi.wal_uploader", fromlist=["main"]), "time") else None

    rc = uploader_main(["--once"], env=env)
    assert rc == 0
    assert FileStorage(stor).exists("wal-2020010100.jsonl")


# ---- bad storage_root (not a directory) ----

def test_storage_root_created_if_missing(tmp_path):
    env, wal, _stor = _env(tmp_path)
    # point at a path that does not exist yet
    new_root = tmp_path / "does-not-exist-yet"
    env["GAPI_STORAGE_ROOT"] = str(new_root)
    append_submission(wal, _sub("S1"), hour_bucket="2020010100")

    rc = uploader_main(["--once"], env=env)
    assert rc == 0
    assert FileStorage(new_root).exists("wal-2020010100.jsonl")
